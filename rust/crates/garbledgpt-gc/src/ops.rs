use fancy_garbling::{CrtBundle, CrtGadgets, Fancy, FancyArithmetic, FancyInput};
use garbledgpt_core::fixed_point::FixedPointConfig;
use swanky_channel::Channel;

pub type GcResult<T> = swanky_error::Result<T>;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CtrRole {
    Garbler,
    Evaluator,
    Dummy,
    Informer,
}

#[allow(clippy::type_complexity)]
pub struct TransformerOps<B, T> {
    pub enc: Box<dyn Fn(&mut B, i64, &mut Channel) -> GcResult<T>>,
    pub garbler_input: Box<dyn Fn(&mut B, i64, &mut Channel) -> GcResult<T>>,
    pub evaluator_input: Box<dyn Fn(&mut B, Option<i64>, &mut Channel) -> GcResult<T>>,
    pub add: Box<dyn Fn(&mut B, &T, &T, &mut Channel) -> GcResult<T>>,
    pub cmul: Box<dyn Fn(&mut B, &T, i64, &mut Channel) -> GcResult<T>>,
    pub proj: Box<dyn Fn(&mut B, &T, Option<i64>, &mut Channel) -> GcResult<T>>,
    pub mul: Box<dyn Fn(&mut B, &T, &T, &mut Channel) -> GcResult<T>>,
    pub rescale: Box<dyn Fn(&mut B, &T, &mut Channel) -> GcResult<T>>,
    pub output: Box<dyn Fn(&mut B, &T, &mut Channel) -> GcResult<Option<i64>>>,
}

impl TransformerOps<(), i64> {
    pub fn plaintext(config: FixedPointConfig) -> Self {
        Self {
            enc: Box::new(|_, v, _| Ok(v)),
            garbler_input: Box::new(|_, v, _| Ok(v)),
            evaluator_input: Box::new(|_, v, _| {
                Ok(v.expect("plaintext evaluator_input needs Some(value)"))
            }),
            add: Box::new(|_, a, b, _| Ok(*a + *b)),
            cmul: Box::new(|_, a, c, _| Ok(*a * c)),
            proj: Box::new(|_, a, w, _| Ok(*a * w.expect("plaintext proj needs Some(weight)"))),
            mul: Box::new(|_, a, b, _| Ok(*a * *b)),
            rescale: Box::new(move |_, acc, _| {
                Ok(rescale_and_saturate(
                    *acc,
                    config.frac_bits,
                    config.total_bits,
                ))
            }),
            output: Box::new(|_, x, _| Ok(Some(*x))),
        }
    }
}

impl<F, W> TransformerOps<F, CrtBundle<W>>
where
    W: Clone + fancy_garbling::HasModulus,
    F: Fancy<Item = W> + FancyInput<Item = W> + FancyArithmetic<Item = W> + CrtGadgets<Item = W>,
{
    pub fn crt(modulus: u128, frac_bits: u32, total_bits: u32, role: CtrRole) -> Self {
        Self {
            enc: Box::new(move |b, v, channel| {
                b.crt_constant_bundle(i64_to_mod_q(v, modulus), modulus, channel)
            }),
            garbler_input: Box::new(move |b, v, channel| {
                b.crt_encode(i64_to_mod_q(v, modulus), modulus, channel)
            }),
            evaluator_input: Box::new(move |b, v, channel| {
                if matches!(role, CtrRole::Dummy | CtrRole::Informer) {
                    b.crt_encode(
                        i64_to_mod_q(
                            v.expect("dummy/informer evaluator_input needs Some(value)"),
                            modulus,
                        ),
                        modulus,
                        channel,
                    )
                } else {
                    b.crt_receive(modulus, channel)
                }
            }),
            add: Box::new(|b, x, y, _| Ok(b.crt_add(x, y))),
            cmul: Box::new(move |b, x, c, _| Ok(b.crt_cmul(x, i64_to_mod_q(c, modulus)))),
            proj: Box::new(move |b, x, maybe_w, channel| {
                let ws = x
                    .wires()
                    .iter()
                    .map(|wire| {
                        let q = wire.modulus();
                        if matches!(role, CtrRole::Evaluator) {
                            b.proj(wire, q, None, channel)
                        } else {
                            let weight =
                                maybe_w.expect("garbler/dummy/informer proj needs Some(weight)");
                            let wr = mod_u16(weight, q);
                            let table = (0..q)
                                .map(|xr| ((xr as u32 * wr as u32) % q as u32) as u16)
                                .collect::<Vec<_>>();
                            b.proj(wire, q, Some(table), channel)
                        }
                    })
                    .collect::<GcResult<Vec<W>>>()?;
                Ok(CrtBundle::new(ws))
            }),
            mul: Box::new(|b, x, y, channel| b.crt_mul(x, y, channel)),
            rescale: Box::new(move |b, x, channel| {
                let ws = x
                    .wires()
                    .iter()
                    .map(|wire| {
                        let q = wire.modulus();
                        let scale_mod_q = ((1_u128 << frac_bits) % q as u128) as u16;
                        let inv = mod_inv(scale_mod_q, q)
                            .expect("scale must be invertible modulo each CRT prime");
                        let table = (0..q)
                            .map(|xr| ((xr as u32 * inv as u32) % q as u32) as u16)
                            .collect::<Vec<_>>();
                        if matches!(role, CtrRole::Evaluator) {
                            b.proj(wire, q, None, channel)
                        } else {
                            b.proj(wire, q, Some(table), channel)
                        }
                    })
                    .collect::<GcResult<Vec<W>>>()?;
                Ok(CrtBundle::new(ws))
            }),
            output: Box::new(move |b, x, channel| {
                Ok(b.crt_output(x, channel)?
                    .map(|v| saturate_i64(mod_q_to_i64(v, modulus), total_bits)))
            }),
        }
    }
}

impl<F, W> TransformerOps<F, CrtBundle<W>>
where
    W: Clone + fancy_garbling::HasModulus,
    F: Fancy<Item = W> + FancyArithmetic<Item = W> + CrtGadgets<Item = W>,
{
    pub fn crt_evaluator(modulus: u128, _frac_bits: u32, total_bits: u32) -> Self {
        Self {
            enc: Box::new(move |b, v, channel| {
                b.crt_constant_bundle(i64_to_mod_q(v, modulus), modulus, channel)
            }),
            garbler_input: Box::new(|_, _, _| {
                swanky_error::bail!(
                    swanky_error::ErrorKind::UnsupportedError,
                    "garbler_input unsupported for evaluator backend"
                )
            }),
            evaluator_input: Box::new(|_, _, _| {
                swanky_error::bail!(
                    swanky_error::ErrorKind::UnsupportedError,
                    "evaluator_input unsupported for evaluator backend"
                )
            }),
            add: Box::new(|b, x, y, _| Ok(b.crt_add(x, y))),
            cmul: Box::new(move |b, x, c, _| Ok(b.crt_cmul(x, i64_to_mod_q(c, modulus)))),
            proj: Box::new(move |b, x, _, channel| {
                let ws = x
                    .wires()
                    .iter()
                    .map(|wire| b.proj(wire, wire.modulus(), None, channel))
                    .collect::<GcResult<Vec<W>>>()?;
                Ok(CrtBundle::new(ws))
            }),
            mul: Box::new(|b, x, y, channel| b.crt_mul(x, y, channel)),
            rescale: Box::new(move |b, x, channel| {
                let ws = x
                    .wires()
                    .iter()
                    .map(|wire| b.proj(wire, wire.modulus(), None, channel))
                    .collect::<GcResult<Vec<W>>>()?;
                Ok(CrtBundle::new(ws))
            }),
            output: Box::new(move |b, x, channel| {
                Ok(b.crt_output(x, channel)?
                    .map(|v| saturate_i64(mod_q_to_i64(v, modulus), total_bits)))
            }),
        }
    }
}

pub fn i64_to_mod_q(value: i64, q: u128) -> u128 {
    let q_i = q as i128;
    let x = value as i128;
    let r = ((x % q_i) + q_i) % q_i;
    r as u128
}

pub fn mod_q_to_i64(value: u128, q: u128) -> i64 {
    let half = q / 2;
    if value <= half {
        value as i64
    } else {
        (value as i128 - q as i128) as i64
    }
}

pub fn crt_modulus_odd_10_primes() -> u128 {
    [3_u128, 5, 7, 11, 13, 17, 19, 23, 29, 31]
        .iter()
        .product::<u128>()
}

fn mod_u16(value: i64, q: u16) -> u16 {
    i64_to_mod_q(value, q as u128) as u16
}

fn mod_inv(a: u16, m: u16) -> Option<u16> {
    let (mut t, mut new_t) = (0_i64, 1_i64);
    let (mut r, mut new_r) = (m as i64, a as i64);
    while new_r != 0 {
        let q = r / new_r;
        (t, new_t) = (new_t, t - q * new_t);
        (r, new_r) = (new_r, r - q * new_r);
    }
    if r != 1 {
        return None;
    }
    if t < 0 {
        t += m as i64;
    }
    Some(t as u16)
}

fn saturate_i64(v: i64, total_bits: u32) -> i64 {
    let max_fixed = (1_i64 << (total_bits - 1)) - 1;
    let min_fixed = -(1_i64 << (total_bits - 1));
    v.clamp(min_fixed, max_fixed)
}

fn rescale_and_saturate(acc: i64, frac_bits: u32, total_bits: u32) -> i64 {
    let acc = acc as i128;
    let scale = 1_i128 << frac_bits;
    let half = scale >> 1;
    let rescaled = if acc >= 0 {
        (acc + half) / scale
    } else {
        -(((-acc) + half) / scale)
    };
    let max_fixed = (1_i128 << (total_bits - 1)) - 1;
    let min_fixed = -(1_i128 << (total_bits - 1));
    rescaled.clamp(min_fixed, max_fixed) as i64
}
