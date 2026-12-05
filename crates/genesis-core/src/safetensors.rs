use crate::dtype::{DType, ParseDTypeError};
use memmap2::Mmap;
use serde::Deserialize;
use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::path::{Path, PathBuf};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum SafetensorsError {
    #[error("I/O error reading {path}: {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("safetensors file {path} is truncated (len={len}, needed at least {needed})")]
    Truncated {
        path: PathBuf,
        len: usize,
        needed: usize,
    },
    #[error("safetensors header in {path} is invalid UTF-8/JSON: {source}")]
    InvalidHeader {
        path: PathBuf,
        #[source]
        source: serde_json::Error,
    },
    #[error("invalid dtype for tensor {tensor}: {source}")]
    InvalidDType {
        tensor: String,
        #[source]
        source: ParseDTypeError,
    },
    #[error("invalid data offsets [{start}, {end}) for tensor {tensor} (data section len={data_len})")]
    InvalidOffsets {
        tensor: String,
        start: usize,
        end: usize,
        data_len: usize,
    },
    #[error("byte length mismatch for tensor {tensor}: shape {shape:?} * {dtype} expects {expected} bytes, got {actual}")]
    ByteLengthMismatch {
        tensor: String,
        shape: Vec<usize>,
        dtype: DType,
        expected: usize,
        actual: usize,
    },
    #[error("duplicate tensor name across shards: {0}")]
    DuplicateTensor(String),
    #[error("index JSON parse error for {path}: {source}")]
    InvalidIndex {
        path: PathBuf,
        #[source]
        source: serde_json::Error,
    },
    #[error("tensor not found: {0}")]
    NotFound(String),
}

#[derive(Debug, Clone)]
pub struct TensorInfo {
    pub name: String,
    pub dtype: DType,
    pub shape: Vec<usize>,
    /// Byte offset relative to the start of the shard's tensor data section.
    pub data_start: usize,
    pub data_end: usize,
    pub shard_index: usize,
}

impl TensorInfo {
    pub fn numel(&self) -> usize {
        self.shape.iter().copied().product::<usize>()
    }

    pub fn nbytes(&self) -> usize {
        self.data_end - self.data_start
    }
}

#[derive(Debug, Deserialize)]
struct RawTensorEntry {
    dtype: String,
    shape: Vec<usize>,
    data_offsets: [usize; 2],
}

/// Zero-copy memory-mapped single `.safetensors` file.
pub struct SafetensorsFile {
    path: PathBuf,
    mmap: Mmap,
    data_offset: usize,
    metadata: BTreeMap<String, String>,
    tensors: BTreeMap<String, TensorInfo>,
}

impl SafetensorsFile {
    pub fn open(path: impl AsRef<Path>) -> Result<Self, SafetensorsError> {
        let path = path.as_ref().to_path_buf();
        let file = File::open(&path).map_err(|source| SafetensorsError::Io {
            path: path.clone(),
            source,
        })?;
        // SAFETY: We treat the underlying checkpoint file as immutable read-only storage.
        let mmap = unsafe { Mmap::map(&file) }.map_err(|source| SafetensorsError::Io {
            path: path.clone(),
            source,
        })?;

        if mmap.len() < 8 {
            return Err(SafetensorsError::Truncated {
                path,
                len: mmap.len(),
                needed: 8,
            });
        }

        let header_len = u64::from_le_bytes(mmap[0..8].try_into().unwrap()) as usize;
        let data_offset = 8usize
            .checked_add(header_len)
            .ok_or(SafetensorsError::Truncated {
                path: path.clone(),
                len: mmap.len(),
                needed: usize::MAX,
            })?;

        if data_offset > mmap.len() {
            return Err(SafetensorsError::Truncated {
                path,
                len: mmap.len(),
                needed: data_offset,
            });
        }

        let raw_map: BTreeMap<String, serde_json::Value> =
            serde_json::from_slice(&mmap[8..data_offset]).map_err(|source| {
                SafetensorsError::InvalidHeader {
                    path: path.clone(),
                    source,
                }
            })?;

        let data_len = mmap.len() - data_offset;
        let mut metadata = BTreeMap::new();
        let mut tensors = BTreeMap::new();

        for (key, value) in raw_map {
            if key == "__metadata__" {
                if let Some(obj) = value.as_object() {
                    for (mk, mv) in obj {
                        let s = mv
                            .as_str()
                            .map(ToOwned::to_owned)
                            .unwrap_or_else(|| mv.to_string());
                        metadata.insert(mk.clone(), s);
                    }
                }
                continue;
            }

            let entry: RawTensorEntry = serde_json::from_value(value).map_err(|source| {
                SafetensorsError::InvalidHeader {
                    path: path.clone(),
                    source,
                }
            })?;

            let dtype = DType::from_safetensors_str(&entry.dtype).map_err(|source| {
                SafetensorsError::InvalidDType {
                    tensor: key.clone(),
                    source,
                }
            })?;

            let [start, end] = entry.data_offsets;
            if start > end || end > data_len {
                return Err(SafetensorsError::InvalidOffsets {
                    tensor: key,
                    start,
                    end,
                    data_len,
                });
            }

            let numel = entry
                .shape
                .iter()
                .try_fold(1usize, |acc, &d| acc.checked_mul(d))
                .ok_or_else(|| SafetensorsError::ByteLengthMismatch {
                    tensor: key.clone(),
                    shape: entry.shape.clone(),
                    dtype,
                    expected: usize::MAX,
                    actual: end - start,
                })?;
            let expected = numel.saturating_mul(dtype.byte_size());
            let actual = end - start;
            if expected != actual {
                return Err(SafetensorsError::ByteLengthMismatch {
                    tensor: key,
                    shape: entry.shape,
                    dtype,
                    expected,
                    actual,
                });
            }

            tensors.insert(
                key.clone(),
                TensorInfo {
                    name: key,
                    dtype,
                    shape: entry.shape,
                    data_start: start,
                    data_end: end,
                    shard_index: 0,
                },
            );
        }

        Ok(Self {
            path,
            mmap,
            data_offset,
            metadata,
            tensors,
        })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn file_size(&self) -> usize {
        self.mmap.len()
    }

    pub fn metadata(&self) -> &BTreeMap<String, String> {
        &self.metadata
    }

    pub fn tensors(&self) -> &BTreeMap<String, TensorInfo> {
        &self.tensors
    }

    pub fn tensor_info(&self, name: &str) -> Option<&TensorInfo> {
        self.tensors.get(name)
    }

    /// Zero-copy raw byte slice for `name`.
    pub fn tensor_bytes(&self, name: &str) -> Result<&[u8], SafetensorsError> {
        let info = self
            .tensors
            .get(name)
            .ok_or_else(|| SafetensorsError::NotFound(name.to_string()))?;
        let start = self.data_offset + info.data_start;
        let end = self.data_offset + info.data_end;
        Ok(&self.mmap[start..end])
    }

    /// Zero-copy raw byte slice for pre-validated data offsets relative to `data_offset`.
    #[inline]
    pub fn raw_data_slice(&self, data_start: usize, data_end: usize) -> &[u8] {
        let start = self.data_offset + data_start;
        let end = self.data_offset + data_end;
        &self.mmap[start..end]
    }

    /// Advise random access (`MADV_RANDOM`) to disable sequential 128 KiB readahead amplification.
    pub fn advise_random_range(&self, data_start: usize, data_end: usize) {
        #[cfg(unix)]
        {
            let start = self.data_offset + data_start;
            let len = data_end.saturating_sub(data_start);
            let _ = self.mmap.advise_range(memmap2::Advice::Random, start, len);
        }
        #[cfg(not(unix))]
        let _ = (data_start, data_end);
    }

    /// Pre-populate hardware page-table entries (`MADV_POPULATE_READ` on Linux) for zero runtime page faults.
    pub fn populate_read_range(&self, data_start: usize, data_end: usize) {
        #[cfg(target_os = "linux")]
        {
            let start = self.data_offset + data_start;
            let len = data_end.saturating_sub(data_start);
            let _ = self
                .mmap
                .advise_range(memmap2::Advice::PopulateRead, start, len);
        }
        #[cfg(not(target_os = "linux"))]
        let _ = (data_start, data_end);
    }
}

#[derive(Debug, Deserialize)]
struct SafetensorsIndexFile {
    #[serde(default)]
    weight_map: BTreeMap<String, String>,
}

/// Zero-copy view across a single `.safetensors` file or sharded index.
pub struct SafetensorsStore {
    shards: Vec<SafetensorsFile>,
    tensors: BTreeMap<String, TensorInfo>,
}

impl SafetensorsStore {
    /// Open either a single `.safetensors` file or a `*.safetensors.index.json` sharded set.
    pub fn open_from_dir(dir: impl AsRef<Path>) -> Result<Self, SafetensorsError> {
        let dir = dir.as_ref();
        let index_path = dir.join("model.safetensors.index.json");
        if index_path.exists() {
            return Self::open_index(&index_path);
        }
        let single_path = dir.join("model.safetensors");
        if single_path.exists() {
            return Self::open_single(&single_path);
        }
        let shard1 = dir.join("model-00001-of-00001.safetensors");
        Self::open_single(&shard1)
    }

    pub fn open_single(path: impl AsRef<Path>) -> Result<Self, SafetensorsError> {
        let shard = SafetensorsFile::open(path)?;
        let tensors = shard.tensors().clone();
        Ok(Self {
            shards: vec![shard],
            tensors,
        })
    }

    pub fn open_index(index_path: impl AsRef<Path>) -> Result<Self, SafetensorsError> {
        let index_path = index_path.as_ref();
        let dir = index_path.parent().unwrap_or_else(|| Path::new("."));
        let raw = std::fs::read(index_path).map_err(|source| SafetensorsError::Io {
            path: index_path.to_path_buf(),
            source,
        })?;
        let index: SafetensorsIndexFile =
            serde_json::from_slice(&raw).map_err(|source| SafetensorsError::InvalidIndex {
                path: index_path.to_path_buf(),
                source,
            })?;

        let unique_files: BTreeSet<String> = index.weight_map.values().cloned().collect();
        let mut shards = Vec::with_capacity(unique_files.len());
        let mut tensors = BTreeMap::new();

        for (shard_idx, rel_file) in unique_files.into_iter().enumerate() {
            let shard = SafetensorsFile::open(dir.join(&rel_file))?;
            for (name, mut info) in shard.tensors().clone() {
                info.shard_index = shard_idx;
                if tensors.insert(name.clone(), info).is_some() {
                    return Err(SafetensorsError::DuplicateTensor(name));
                }
            }
            shards.push(shard);
        }

        Ok(Self { shards, tensors })
    }

    pub fn shards(&self) -> &[SafetensorsFile] {
        &self.shards
    }

    pub fn tensors(&self) -> &BTreeMap<String, TensorInfo> {
        &self.tensors
    }

    pub fn len(&self) -> usize {
        self.tensors.len()
    }

    pub fn is_empty(&self) -> bool {
        self.tensors.is_empty()
    }

    pub fn total_tensor_bytes(&self) -> usize {
        self.tensors.values().map(TensorInfo::nbytes).sum()
    }

    pub fn total_file_bytes(&self) -> usize {
        self.shards.iter().map(SafetensorsFile::file_size).sum()
    }

    pub fn tensor_info(&self, name: &str) -> Option<&TensorInfo> {
        self.tensors.get(name)
    }

    /// Zero-copy direct mmap slice from pre-resolved `(shard_index, data_start, data_end)`.
    #[inline]
    pub fn raw_shard_slice(&self, shard_index: usize, data_start: usize, data_end: usize) -> &[u8] {
        self.shards[shard_index].raw_data_slice(data_start, data_end)
    }

    pub fn advise_random_shard(&self, shard_index: usize, data_start: usize, data_end: usize) {
        self.shards[shard_index].advise_random_range(data_start, data_end);
    }

    pub fn populate_read_shard(&self, shard_index: usize, data_start: usize, data_end: usize) {
        self.shards[shard_index].populate_read_range(data_start, data_end);
    }

    pub fn tensor_bytes(&self, name: &str) -> Result<&[u8], SafetensorsError> {
        let info = self
            .tensors
            .get(name)
            .ok_or_else(|| SafetensorsError::NotFound(name.to_string()))?;
        self.shards[info.shard_index].tensor_bytes(name)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn roundtrip_synthetic_safetensors() {
        let header = r#"{"__metadata__":{"format":"pt"},"a":{"dtype":"F32","shape":[2,2],"data_offsets":[0,16]},"b":{"dtype":"BF16","shape":[3],"data_offsets":[16,22]}}"#;
        let header_bytes = header.as_bytes();
        let mut buf = Vec::new();
        buf.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
        buf.extend_from_slice(header_bytes);
        for v in [1.0f32, 2.0, 3.0, 4.0] {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        buf.extend_from_slice(&[0u8; 6]);

        let tmp = std::env::temp_dir().join("genesis_test_synthetic.safetensors");
        {
            let mut f = File::create(&tmp).unwrap();
            f.write_all(&buf).unwrap();
        }

        let st = SafetensorsFile::open(&tmp).unwrap();
        assert_eq!(st.tensors().len(), 2);
        assert_eq!(st.metadata().get("format").map(String::as_str), Some("pt"));
        let a = st.tensor_bytes("a").unwrap();
        assert_eq!(a.len(), 16);
        assert_eq!(f32::from_le_bytes(a[0..4].try_into().unwrap()), 1.0);
        assert_eq!(f32::from_le_bytes(a[12..16].try_into().unwrap()), 4.0);
        let b_info = st.tensor_info("b").unwrap();
        assert_eq!(b_info.dtype, DType::BF16);
        assert_eq!(b_info.shape, vec![3]);

        let _ = std::fs::remove_file(&tmp);
    }
}
