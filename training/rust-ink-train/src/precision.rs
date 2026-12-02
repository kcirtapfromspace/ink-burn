//! Mixed precision on CUDA through LibTorch's current autocast functions.
//!
//! `tch::autocast` reaches LibTorch through `at::autocast::set_enabled` and `is_enabled`. LibTorch
//! 2.11 deprecates both and prints a warning on every call, which buries a training log, and
//! they cannot select bfloat16, the precision the reference trained in. LibTorch exports the
//! functions that replaced them as plain functions of scalar arguments, so they are declared
//! here by their symbol names and called directly. A LibTorch without them fails at link time.
use anyhow::{Result, bail};

/// `c10::DeviceType::CUDA`, an `int8_t` enumeration.
const CUDA: i8 = 1;

unsafe extern "C" {
    #[link_name = "_ZN2at8autocast19is_autocast_enabledEN3c1010DeviceTypeE"]
    fn is_autocast_enabled(device_type: i8) -> bool;
    #[link_name = "_ZN2at8autocast20set_autocast_enabledEN3c1010DeviceTypeEb"]
    fn set_autocast_enabled(device_type: i8, enabled: bool);
    #[link_name = "_ZN2at8autocast18get_autocast_dtypeEN3c1010DeviceTypeE"]
    fn get_autocast_dtype(device_type: i8) -> i8;
    #[link_name = "_ZN2at8autocast18set_autocast_dtypeEN3c1010DeviceTypeENS1_10ScalarTypeE"]
    fn set_autocast_dtype(device_type: i8, dtype: i8);
    #[link_name = "_ZN2at8autocast17increment_nestingEv"]
    fn increment_nesting() -> i32;
    #[link_name = "_ZN2at8autocast17decrement_nestingEv"]
    fn decrement_nesting() -> i32;
    #[link_name = "_ZN2at8autocast11clear_cacheEv"]
    fn clear_cache();
}

/// The precision of the model's forward and backward passes on CUDA.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Precision {
    Float32,
    /// Half precision; needs the gradient scaler of `optim::GradScaler` when training.
    Float16,
    /// The reference's choice: float32's range with fewer digits, so no gradient scaler.
    BFloat16,
}

impl Precision {
    pub fn parse(text: &str) -> Result<Self> {
        Ok(match text {
            "float32" => Self::Float32,
            "float16" => Self::Float16,
            "bfloat16" => Self::BFloat16,
            other => bail!("--precision takes float32, float16 or bfloat16, not {other}"),
        })
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Float32 => "float32",
            Self::Float16 => "float16",
            Self::BFloat16 => "bfloat16",
        }
    }

    /// `c10::ScalarType` of the reduced precision, or `None` for float32.
    fn scalar_type(self) -> Option<i8> {
        match self {
            Self::Float32 => None,
            Self::Float16 => Some(5),
            Self::BFloat16 => Some(15),
        }
    }

    /// Whether the forward pass really runs in reduced precision on this machine.
    pub fn is_mixed(self) -> bool {
        self != Self::Float32 && tch::Cuda::is_available()
    }

    /// Runs `f` with LibTorch's autocast on for CUDA in this precision, as
    /// `torch.autocast('cuda', dtype=...)` does, and restores what was set before, also when
    /// `f` panics. Float32, or a machine without CUDA, runs `f` unchanged.
    pub fn scope<T>(self, f: impl FnOnce() -> T) -> T {
        match self.scalar_type().filter(|_| tch::Cuda::is_available()) {
            Some(dtype) => {
                let _guard = Guard::enter(dtype);
                f()
            }
            None => f(),
        }
    }
}

/// Autocast for CUDA, on until dropped.
struct Guard {
    enabled: bool,
    dtype: i8,
}
impl Guard {
    fn enter(dtype: i8) -> Self {
        // SAFETY: these functions take and return scalars and only read and write LibTorch's
        // thread-local autocast state.
        unsafe {
            let guard = Self {
                enabled: is_autocast_enabled(CUDA),
                dtype: get_autocast_dtype(CUDA),
            };
            set_autocast_enabled(CUDA, true);
            set_autocast_dtype(CUDA, dtype);
            increment_nesting();
            guard
        }
    }
}
impl Drop for Guard {
    fn drop(&mut self) {
        // SAFETY: as in `enter`.
        unsafe {
            if decrement_nesting() == 0 {
                clear_cache();
            }
            set_autocast_enabled(CUDA, self.enabled);
            set_autocast_dtype(CUDA, self.dtype);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn state() -> (bool, i8) {
        // SAFETY: scalar reads of LibTorch's thread-local autocast state.
        unsafe { (is_autocast_enabled(CUDA), get_autocast_dtype(CUDA)) }
    }

    #[test]
    fn a_guard_turns_autocast_on_in_its_precision_and_restores_the_state() {
        let before = state();
        assert!(!before.0, "autocast is off by default");
        assert_eq!(
            before.1, 5,
            "LibTorch's default reduced precision on CUDA is float16"
        );
        {
            let _outer = Guard::enter(15);
            assert_eq!(state(), (true, 15));
            {
                let _inner = Guard::enter(5);
                assert_eq!(state(), (true, 5));
            }
            assert_eq!(state(), (true, 15), "an inner scope restores the outer one");
        }
        assert_eq!(state(), before);
        // A panic inside a scope restores the state too.
        let caught = std::panic::catch_unwind(|| {
            let _guard = Guard::enter(15);
            panic!("inside");
        });
        assert!(caught.is_err());
        assert_eq!(state(), before);
    }

    #[test]
    fn names_parse_back_and_float32_never_enters_autocast() -> Result<()> {
        for precision in [Precision::Float32, Precision::Float16, Precision::BFloat16] {
            assert_eq!(Precision::parse(precision.name())?, precision);
        }
        assert!(Precision::parse("half").is_err());
        assert_eq!(Precision::Float32.scope(state), state());
        assert!(!Precision::Float32.is_mixed());
        if !tch::Cuda::is_available() {
            assert_eq!(Precision::BFloat16.scope(state), state());
            assert!(!Precision::BFloat16.is_mixed());
        }
        Ok(())
    }
}
