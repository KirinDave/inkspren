use super::{Result, VisionErrorKind, LATENT_WIDTH};
use inkspren_core::gguf::{Gguf, Value};
use half::slice::{HalfBitsSliceExt, HalfFloatSliceExt};
use std::path::Path;

pub(super) struct Norm {
    pub weight: Vec<f32>,
    pub bias: Vec<f32>,
}

pub(super) struct Linear {
    pub weight: Vec<f32>,
    pub bias: Option<Vec<f32>>,
}

pub(super) struct Block {
    pub ln1: Norm,
    pub qkv: Linear,
    pub attn_out: Linear,
    pub ls1: Vec<f32>,
    pub ln2: Norm,
    pub up: Linear,
    pub down: Linear,
    pub ls2: Vec<f32>,
}

pub(super) struct Weights {
    pub patch: Vec<f32>,
    pub positions: Vec<f32>,
    pub cls: Vec<f32>,
    pub pre: Norm,
    pub blocks: Vec<Block>,
    pub mm1: Linear,
    pub mm2: Linear,
    pub eps: f32,
    pub mean: [f32; 3],
    pub std: [f32; 3],
}

const D: u64 = 1024;
const FF: u64 = 4096;
const LAYERS: u64 = 23;

impl Weights {
    pub fn open(path: &Path) -> Result<Self> {
        let path = path
            .to_str()
            .ok_or(VisionErrorKind::NonUtf8ProjectorPath)?;
        let gguf = Gguf::open(path)?;
        let valid_geometry = [
            ("projection_dim", LATENT_WIDTH as u64),
            ("image_size", 640),
            ("patch_size", 20),
            ("embedding_length", D),
            ("feed_forward_length", FF),
            ("block_count", LAYERS),
            ("attention.head_count", 16),
            ("spatial_merge_size", 2),
        ]
        .into_iter()
        .all(|(key, expected)| {
            matches!(gguf.kv.get(format!("clip.vision.{key}").as_str()), Some(Value::U(actual)) if *actual == expected)
        });
        if !valid_geometry
            || !matches!(gguf.kv.get("clip.vision.projector_type"), Some(Value::S(kind)) if kind == "inkling2v")
        {
            return Err(VisionErrorKind::IncompatibleProjectorGeometry.into());
        }
        let eps = match gguf.kv.get("clip.vision.attention.layer_norm_epsilon") {
            Some(Value::F(eps)) if eps.is_finite() && *eps > 0.0 => *eps as f32,
            _ => return Err(VisionErrorKind::InvalidLayerNormEpsilon.into()),
        };
        let rgb = |key: &'static str| -> Result<[f32; 3]> {
            let Some(Value::AF(values)) = gguf.kv.get(key) else {
                return Err(VisionErrorKind::MissingMetadata { key }.into());
            };
            let [a, b, c] = values.as_slice() else {
                return Err(VisionErrorKind::InvalidRgbMetadata {
                    key,
                    got: values.len(),
                }
                .into());
            };
            Ok([*a as f32, *b as f32, *c as f32])
        };
        let mean = rgb("clip.vision.image_mean")?;
        let std = rgb("clip.vision.image_std")?;
        if !mean.into_iter().all(f32::is_finite)
            || !std
                .into_iter()
                .all(|value| value.is_finite() && value > 0.0)
        {
            return Err(VisionErrorKind::InvalidChannelNormalization.into());
        }
        let gguf = &gguf;
        let mut blocks = Vec::with_capacity(LAYERS as usize);
        for i in 0..LAYERS {
            let name = |suffix| format!("v.blk.{i}.{suffix}");
            let mut qkv = Linear {
                weight: Vec::with_capacity((3 * D * D) as usize),
                bias: Some(Vec::with_capacity((3 * D) as usize)),
            };
            for suffix in ["attn_q", "attn_k", "attn_v"] {
                let name = name(suffix);
                f16_into(gguf, &format!("{name}.weight"), &[D, D], &mut qkv.weight)?;
                qkv.bias
                    .as_mut()
                    .unwrap()
                    .extend(vector(gguf, &format!("{name}.bias"), D)?);
            }
            blocks.push(Block {
                ln1: norm(gguf, &name("ln1"))?,
                qkv,
                attn_out: linear(gguf, &name("attn_out"), D, D, true)?,
                ls1: vector(gguf, &name("ls1.weight"), D)?,
                ln2: norm(gguf, &name("ln2"))?,
                up: linear(gguf, &name("ffn_up"), D, FF, true)?,
                down: linear(gguf, &name("ffn_down"), FF, D, true)?,
                ls2: vector(gguf, &name("ls2.weight"), D)?,
            });
        }
        let mut cls = vector(gguf, "v.class_embd", D)?;
        for (value, position) in
            cls.iter_mut()
                .zip(vector(gguf, "v.class_position_embd.weight", D)?)
        {
            *value += position;
        }
        let mut patch = Vec::new();
        f16_into(gguf, "v.patch_embd.weight", &[20, 20, 3, D], &mut patch)?;
        Ok(Self {
            patch,
            positions: data(gguf, "v.position_embd.weight", 0, &[D, D])?
                .chunks_exact(4)
                .map(|bytes| f32::from_le_bytes(bytes.try_into().unwrap()))
                .collect(),
            cls,
            pre: norm(gguf, "v.pre_ln")?,
            blocks,
            mm1: linear(gguf, "mm.1", FF, FF, false)?,
            mm2: linear(gguf, "mm.2", FF, LATENT_WIDTH as u64, false)?,
            eps,
            mean,
            std,
        })
    }
}

fn norm(g: &Gguf, name: &str) -> Result<Norm> {
    Ok(Norm {
        weight: vector(g, &format!("{name}.weight"), D)?,
        bias: vector(g, &format!("{name}.bias"), D)?,
    })
}

fn linear(g: &Gguf, name: &str, input: u64, output: u64, bias: bool) -> Result<Linear> {
    let mut weight = Vec::new();
    f16_into(g, &format!("{name}.weight"), &[input, output], &mut weight)?;
    Ok(Linear {
        weight,
        bias: bias
            .then(|| vector(g, &format!("{name}.bias"), output))
            .transpose()?,
    })
}

fn vector(g: &Gguf, name: &str, width: u64) -> Result<Vec<f32>> {
    Ok(data(g, name, 0, &[width])?
        .chunks_exact(4)
        .map(|bytes| f32::from_le_bytes(bytes.try_into().unwrap()))
        .collect())
}

fn f16_into(g: &Gguf, name: &str, shape: &[u64], target: &mut Vec<f32>) -> Result<()> {
    let bytes = data(g, name, 1, shape)?;
    // u16 accepts every bit pattern. The GGUF alignment keeps the halfwords aligned.
    let (prefix, bits, suffix) = unsafe { bytes.align_to::<u16>() };
    if !prefix.is_empty() || !suffix.is_empty() {
        return Err(VisionErrorKind::UnalignedTensor { name: name.into() }.into());
    }
    let start = target.len();
    target.resize(start + bits.len(), 0.0);
    bits.reinterpret_cast::<half::f16>()
        .convert_to_f32_slice(&mut target[start..]);
    Ok(())
}

fn data<'a>(g: &'a Gguf, name: &str, ty: u32, shape: &[u64]) -> Result<&'a [u8]> {
    let Some(tensor) = g.opt(name) else {
        return Err(VisionErrorKind::MissingTensor { name: name.into() }.into());
    };
    if tensor.ty != ty || tensor.ne != shape {
        return Err(VisionErrorKind::UnexpectedTensorLayout {
            name: name.into(),
            got_ty: tensor.ty,
            expected_ty: ty,
            got_shape: tensor.ne.clone(),
            expected_shape: shape.to_vec(),
        }
        .into());
    }
    Ok(g.bytes(tensor))
}
