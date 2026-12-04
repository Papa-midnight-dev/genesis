use std::fmt;
use thiserror::Error;

#[derive(Debug, Error)]
#[error("unsupported safetensors dtype: {0}")]
pub struct ParseDTypeError(pub String);

/// Safetensors element data type.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum DType {
    Bool,
    U8,
    I8,
    I16,
    U16,
    F16,
    BF16,
    F8E4M3,
    F8E5M2,
    I32,
    U32,
    F32,
    I64,
    U64,
    F64,
}

impl DType {
    pub fn from_safetensors_str(s: &str) -> Result<Self, ParseDTypeError> {
        match s {
            "BOOL" => Ok(Self::Bool),
            "U8" => Ok(Self::U8),
            "I8" => Ok(Self::I8),
            "I16" => Ok(Self::I16),
            "U16" => Ok(Self::U16),
            "F16" => Ok(Self::F16),
            "BF16" => Ok(Self::BF16),
            "F8_E4M3" => Ok(Self::F8E4M3),
            "F8_E5M2" => Ok(Self::F8E5M2),
            "I32" => Ok(Self::I32),
            "U32" => Ok(Self::U32),
            "F32" => Ok(Self::F32),
            "I64" => Ok(Self::I64),
            "U64" => Ok(Self::U64),
            "F64" => Ok(Self::F64),
            other => Err(ParseDTypeError(other.to_string())),
        }
    }

    pub const fn byte_size(self) -> usize {
        match self {
            Self::Bool | Self::U8 | Self::I8 | Self::F8E4M3 | Self::F8E5M2 => 1,
            Self::I16 | Self::U16 | Self::F16 | Self::BF16 => 2,
            Self::I32 | Self::U32 | Self::F32 => 4,
            Self::I64 | Self::U64 | Self::F64 => 8,
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Bool => "BOOL",
            Self::U8 => "U8",
            Self::I8 => "I8",
            Self::I16 => "I16",
            Self::U16 => "U16",
            Self::F16 => "F16",
            Self::BF16 => "BF16",
            Self::F8E4M3 => "F8_E4M3",
            Self::F8E5M2 => "F8_E5M2",
            Self::I32 => "I32",
            Self::U32 => "U32",
            Self::F32 => "F32",
            Self::I64 => "I64",
            Self::U64 => "U64",
            Self::F64 => "F64",
        }
    }
}

impl fmt::Display for DType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}
