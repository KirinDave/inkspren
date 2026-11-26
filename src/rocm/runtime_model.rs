use super::*;
use crate::gguf::T_IQ2_XXS;
use crate::rocm::SessionKind;

/// Registration is explicit; the discriminator chooses a binder, not a fallback.
#[derive(Clone, Copy, Eq, PartialEq)]
pub enum RuntimeFormat {
    Q4,
    #[cfg(feature = "rocm-iq3")]
    Iq3,
}

pub enum RuntimeExperts {
    Q4(Q4Experts),
    #[cfg(feature = "rocm-iq3")]
    Iq3(Iq3Experts),
}

pub type RuntimeModel = BoundModel<RuntimeFormat>;

impl RuntimeModel {
    pub fn is_iq3(&self) -> bool {
        self.layers[0].experts.q4().is_none()
    }

    pub(in crate::rocm) fn load_runtime(path: &str, kind: SessionKind) -> Result<Self, Er> {
        let g = Gguf::open(path)?;
        if !matches!(g.opt("blk.0.ffn_gate_up_exps.weight"), Some(t) if t.ty == T_IQ2_XXS) {
            return bind_format(g, RuntimeFormat::Q4);
        }
        match kind {
            SessionKind::Command => {}
            SessionKind::PrivateChat => {
                return Err("IQ3 does not support --reuse-prefix-tokens".into())
            }
            SessionKind::Messages => return Err("IQ3 does not support serve".into()),
        }
        #[cfg(feature = "rocm-iq3")]
        return bind_format(g, RuntimeFormat::Iq3);
        #[cfg(not(feature = "rocm-iq3"))]
        Err("IQ3 requires a build with --features rocm-iq3".into())
    }
}

impl RuntimeExperts {
    pub fn q4(&self) -> Option<&Q4Experts> {
        match self {
            Self::Q4(e) => Some(e),
            #[cfg(feature = "rocm-iq3")]
            Self::Iq3(_) => None,
        }
    }
}

impl WeightFormat for RuntimeFormat {
    type Dense = QW;
    type Small = QW;
    type Experts = RuntimeExperts;
    type Head = QW;
}

impl BindFormat for RuntimeFormat {
    fn alignment(&self) -> usize {
        match self {
            Self::Q4 => Q4.alignment(),
            #[cfg(feature = "rocm-iq3")]
            Self::Iq3 => Iq3.alignment(),
        }
    }

    fn metadata(&self, g: &Gguf) -> Result<(), Er> {
        match self {
            Self::Q4 => Q4.metadata(g),
            #[cfg(feature = "rocm-iq3")]
            Self::Iq3 => Iq3.metadata(g),
        }
    }

    fn layer_geometry(&self, layer: usize, swa: bool, rows: u32) -> Result<(), Er> {
        match self {
            Self::Q4 => Q4.layer_geometry(layer, swa, rows),
            #[cfg(feature = "rocm-iq3")]
            Self::Iq3 => Iq3.layer_geometry(layer, swa, rows),
        }
    }

    #[cfg(any(test, feature = "rocm-iq3"))]
    fn check_roles(&self, g: &Gguf, pb: &[String], sets: &[WeightSet]) -> Result<(), Er> {
        match self {
            Self::Q4 => Q4.check_roles(g, pb, sets),
            #[cfg(feature = "rocm-iq3")]
            Self::Iq3 => Iq3.check_roles(g, pb, sets),
        }
    }

    fn dense(&self, set: &mut SetPlanner, g: &Gguf, name: &str, role: DenseRole) -> Result<QW, Er> {
        match self {
            Self::Q4 => Q4.dense(set, g, name, role),
            #[cfg(feature = "rocm-iq3")]
            Self::Iq3 => Iq3.dense(set, g, name, role).map(DenseProjection::matrix),
        }
    }

    fn small(&self, set: &mut SetPlanner, g: &Gguf, name: &str, rows: u64) -> Result<QW, Er> {
        match self {
            Self::Q4 => Q4.small(set, g, name, rows),
            #[cfg(feature = "rocm-iq3")]
            Self::Iq3 => Iq3.small(set, g, name, rows).map(Bf16Projection::matrix),
        }
    }

    fn experts(
        &self,
        set: &mut SetPlanner,
        pb: &mut Pb,
        g: &Gguf,
        layer: usize,
    ) -> Result<RuntimeExperts, Er> {
        match self {
            Self::Q4 => Q4.experts(set, pb, g, layer).map(RuntimeExperts::Q4),
            #[cfg(feature = "rocm-iq3")]
            Self::Iq3 => Iq3.experts(set, pb, g, layer).map(RuntimeExperts::Iq3),
        }
    }

    fn head(&self, set: &mut SetPlanner, g: &Gguf, rows: u64) -> Result<QW, Er> {
        match self {
            Self::Q4 => Q4.head(set, g, rows),
            #[cfg(feature = "rocm-iq3")]
            Self::Iq3 => Iq3.head(set, g, rows).map(Q5KOutput::matrix),
        }
    }
}
