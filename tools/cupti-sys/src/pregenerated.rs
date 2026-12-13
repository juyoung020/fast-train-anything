#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct __BindgenBitfieldUnit<Storage> {
    storage: Storage,
}
impl<Storage> __BindgenBitfieldUnit<Storage> {
    #[inline]
    pub const fn new(storage: Storage) -> Self {
        Self { storage }
    }
}
impl<Storage> __BindgenBitfieldUnit<Storage>
where
    Storage: AsRef<[u8]> + AsMut<[u8]>,
{
    #[inline]
    fn extract_bit(byte: u8, index: usize) -> bool {
        let bit_index = if cfg!(target_endian = "big") {
            7 - (index % 8)
        } else {
            index % 8
        };
        let mask = 1 << bit_index;
        byte & mask == mask
    }
    #[inline]
    pub fn get_bit(&self, index: usize) -> bool {
        debug_assert!(index / 8 < self.storage.as_ref().len());
        let byte_index = index / 8;
        let byte = self.storage.as_ref()[byte_index];
        Self::extract_bit(byte, index)
    }
    #[inline]
    pub unsafe fn raw_get_bit(this: *const Self, index: usize) -> bool {
        debug_assert!(index / 8 < core::mem::size_of::<Storage>());
        let byte_index = index / 8;
        let byte = unsafe {
            *(core::ptr::addr_of!((*this).storage) as *const u8).offset(byte_index as isize)
        };
        Self::extract_bit(byte, index)
    }
    #[inline]
    fn change_bit(byte: u8, index: usize, val: bool) -> u8 {
        let bit_index = if cfg!(target_endian = "big") {
            7 - (index % 8)
        } else {
            index % 8
        };
        let mask = 1 << bit_index;
        if val { byte | mask } else { byte & !mask }
    }
    #[inline]
    pub fn set_bit(&mut self, index: usize, val: bool) {
        debug_assert!(index / 8 < self.storage.as_ref().len());
        let byte_index = index / 8;
        let byte = &mut self.storage.as_mut()[byte_index];
        *byte = Self::change_bit(*byte, index, val);
    }
    #[inline]
    pub unsafe fn raw_set_bit(this: *mut Self, index: usize, val: bool) {
        debug_assert!(index / 8 < core::mem::size_of::<Storage>());
        let byte_index = index / 8;
        let byte = unsafe {
            (core::ptr::addr_of_mut!((*this).storage) as *mut u8).offset(byte_index as isize)
        };
        unsafe { *byte = Self::change_bit(*byte, index, val) };
    }
    #[inline]
    pub fn get(&self, bit_offset: usize, bit_width: u8) -> u64 {
        debug_assert!(bit_width <= 64);
        debug_assert!(bit_offset / 8 < self.storage.as_ref().len());
        debug_assert!((bit_offset + (bit_width as usize)) / 8 <= self.storage.as_ref().len());
        let mut val = 0;
        for i in 0..(bit_width as usize) {
            if self.get_bit(i + bit_offset) {
                let index = if cfg!(target_endian = "big") {
                    bit_width as usize - 1 - i
                } else {
                    i
                };
                val |= 1 << index;
            }
        }
        val
    }
    #[inline]
    pub unsafe fn raw_get(this: *const Self, bit_offset: usize, bit_width: u8) -> u64 {
        debug_assert!(bit_width <= 64);
        debug_assert!(bit_offset / 8 < core::mem::size_of::<Storage>());
        debug_assert!((bit_offset + (bit_width as usize)) / 8 <= core::mem::size_of::<Storage>());
        let mut val = 0;
        for i in 0..(bit_width as usize) {
            if unsafe { Self::raw_get_bit(this, i + bit_offset) } {
                let index = if cfg!(target_endian = "big") {
                    bit_width as usize - 1 - i
                } else {
                    i
                };
                val |= 1 << index;
            }
        }
        val
    }
    #[inline]
    pub fn set(&mut self, bit_offset: usize, bit_width: u8, val: u64) {
        debug_assert!(bit_width <= 64);
        debug_assert!(bit_offset / 8 < self.storage.as_ref().len());
        debug_assert!((bit_offset + (bit_width as usize)) / 8 <= self.storage.as_ref().len());
        for i in 0..(bit_width as usize) {
            let mask = 1 << i;
            let val_bit_is_set = val & mask == mask;
            let index = if cfg!(target_endian = "big") {
                bit_width as usize - 1 - i
            } else {
                i
            };
            self.set_bit(index + bit_offset, val_bit_is_set);
        }
    }
    #[inline]
    pub unsafe fn raw_set(this: *mut Self, bit_offset: usize, bit_width: u8, val: u64) {
        debug_assert!(bit_width <= 64);
        debug_assert!(bit_offset / 8 < core::mem::size_of::<Storage>());
        debug_assert!((bit_offset + (bit_width as usize)) / 8 <= core::mem::size_of::<Storage>());
        for i in 0..(bit_width as usize) {
            let mask = 1 << i;
            let val_bit_is_set = val & mask == mask;
            let index = if cfg!(target_endian = "big") {
                bit_width as usize - 1 - i
            } else {
                i
            };
            unsafe { Self::raw_set_bit(this, index + bit_offset, val_bit_is_set) };
        }
    }
}
pub const CUPTI_API_VERSION: u32 = 130400;
pub const CUPTI_SUBSCRIBER_NAME_MAX_LEN: u32 = 53;
pub const CUPTI_OLD_SUBSCRIBER_NAME_MIN_LEN: u32 = 64;
pub const CUPTILP64: u32 = 1;
pub const CUPTI_MAX_DEVICES: u32 = 256;
pub const CUPTI_INVALID_CONTEXT_ID: u32 = 0;
pub const CUPTI_INVALID_STREAM_ID: u32 = 0;
pub const CUPTI_SOURCE_LOCATOR_ID_UNKNOWN: u32 = 0;
pub const CUPTI_FUNCTION_INDEX_ID_INVALID: u32 = 0;
pub const CUPTI_CORRELATION_ID_UNKNOWN: u32 = 0;
pub const CUPTI_GRID_ID_UNKNOWN: u32 = 0;
pub const CUPTI_TIMESTAMP_UNKNOWN: u32 = 0;
pub const CUPTI_AUTO_BOOST_INVALID_CLIENT_PID: u32 = 0;
pub const CUPTI_DECOMPRESSED_BYTES_UNKNOWN: u32 = 0;
pub const CUPTI_MAX_GPUS: u32 = 32;
pub const CUPTI_MAX_NVLINK_PORTS: u32 = 256;
pub const CUPTI_STALL_REASON_STRING_SIZE: u32 = 128;
pub type ULONG_PTR = ::std::os::raw::c_ulonglong;
pub type SIZE_T = ULONG_PTR;
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct _NV_MEMORY_RANGE {
    pub BaseAddress: *mut ::std::os::raw::c_void,
    pub Length: SIZE_T,
}
impl Default for _NV_MEMORY_RANGE {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
pub type NV_MEMORY_RANGE = _NV_MEMORY_RANGE;
pub type CUdevice_v1 = ::std::os::raw::c_int;
pub type CUdevice = CUdevice_v1;
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUctx_st {
    _unused: [u8; 0],
}
pub type CUcontext = *mut CUctx_st;
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUevent_st {
    _unused: [u8; 0],
}
pub type CUevent = *mut CUevent_st;
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUstream_st {
    _unused: [u8; 0],
}
pub type CUstream = *mut CUstream_st;
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUgraph_st {
    _unused: [u8; 0],
}
pub type CUgraph = *mut CUgraph_st;
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUgraphNode_st {
    _unused: [u8; 0],
}
pub type CUgraphNode = *mut CUgraphNode_st;
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUgraphExec_st {
    _unused: [u8; 0],
}
pub type CUgraphExec = *mut CUgraphExec_st;
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUgraphDeviceUpdatableNode_st {
    _unused: [u8; 0],
}
pub type CUgraphDeviceNode = *mut CUgraphDeviceUpdatableNode_st;
#[repr(C)]
#[derive(Debug, Default, Copy, Clone)]
pub struct CUuuid_st {
    pub bytes: [::std::os::raw::c_char; 16usize],
}
pub type CUuuid = CUuuid_st;
pub const CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK: CUdevice_attribute_enum = 1;
pub const CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_X: CUdevice_attribute_enum = 2;
pub const CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_Y: CUdevice_attribute_enum = 3;
pub const CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_Z: CUdevice_attribute_enum = 4;
pub const CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_X: CUdevice_attribute_enum = 5;
pub const CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Y: CUdevice_attribute_enum = 6;
pub const CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Z: CUdevice_attribute_enum = 7;
pub const CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK: CUdevice_attribute_enum = 8;
pub const CU_DEVICE_ATTRIBUTE_SHARED_MEMORY_PER_BLOCK: CUdevice_attribute_enum = 8;
pub const CU_DEVICE_ATTRIBUTE_TOTAL_CONSTANT_MEMORY: CUdevice_attribute_enum = 9;
pub const CU_DEVICE_ATTRIBUTE_WARP_SIZE: CUdevice_attribute_enum = 10;
pub const CU_DEVICE_ATTRIBUTE_MAX_PITCH: CUdevice_attribute_enum = 11;
pub const CU_DEVICE_ATTRIBUTE_MAX_REGISTERS_PER_BLOCK: CUdevice_attribute_enum = 12;
pub const CU_DEVICE_ATTRIBUTE_REGISTERS_PER_BLOCK: CUdevice_attribute_enum = 12;
pub const CU_DEVICE_ATTRIBUTE_CLOCK_RATE: CUdevice_attribute_enum = 13;
pub const CU_DEVICE_ATTRIBUTE_TEXTURE_ALIGNMENT: CUdevice_attribute_enum = 14;
pub const CU_DEVICE_ATTRIBUTE_GPU_OVERLAP: CUdevice_attribute_enum = 15;
pub const CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT: CUdevice_attribute_enum = 16;
pub const CU_DEVICE_ATTRIBUTE_KERNEL_EXEC_TIMEOUT: CUdevice_attribute_enum = 17;
pub const CU_DEVICE_ATTRIBUTE_INTEGRATED: CUdevice_attribute_enum = 18;
pub const CU_DEVICE_ATTRIBUTE_CAN_MAP_HOST_MEMORY: CUdevice_attribute_enum = 19;
pub const CU_DEVICE_ATTRIBUTE_COMPUTE_MODE: CUdevice_attribute_enum = 20;
pub const CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE1D_WIDTH: CUdevice_attribute_enum = 21;
pub const CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE2D_WIDTH: CUdevice_attribute_enum = 22;
pub const CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE2D_HEIGHT: CUdevice_attribute_enum = 23;
pub const CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE3D_WIDTH: CUdevice_attribute_enum = 24;
pub const CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE3D_HEIGHT: CUdevice_attribute_enum = 25;
pub const CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE3D_DEPTH: CUdevice_attribute_enum = 26;
pub const CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE2D_LAYERED_WIDTH: CUdevice_attribute_enum = 27;
pub const CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE2D_LAYERED_HEIGHT: CUdevice_attribute_enum = 28;
pub const CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE2D_LAYERED_LAYERS: CUdevice_attribute_enum = 29;
pub const CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE2D_ARRAY_WIDTH: CUdevice_attribute_enum = 27;
pub const CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE2D_ARRAY_HEIGHT: CUdevice_attribute_enum = 28;
pub const CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE2D_ARRAY_NUMSLICES: CUdevice_attribute_enum = 29;
pub const CU_DEVICE_ATTRIBUTE_SURFACE_ALIGNMENT: CUdevice_attribute_enum = 30;
pub const CU_DEVICE_ATTRIBUTE_CONCURRENT_KERNELS: CUdevice_attribute_enum = 31;
pub const CU_DEVICE_ATTRIBUTE_ECC_ENABLED: CUdevice_attribute_enum = 32;
pub const CU_DEVICE_ATTRIBUTE_PCI_BUS_ID: CUdevice_attribute_enum = 33;
pub const CU_DEVICE_ATTRIBUTE_PCI_DEVICE_ID: CUdevice_attribute_enum = 34;
pub const CU_DEVICE_ATTRIBUTE_TCC_DRIVER: CUdevice_attribute_enum = 35;
pub const CU_DEVICE_ATTRIBUTE_MEMORY_CLOCK_RATE: CUdevice_attribute_enum = 36;
pub const CU_DEVICE_ATTRIBUTE_GLOBAL_MEMORY_BUS_WIDTH: CUdevice_attribute_enum = 37;
pub const CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE: CUdevice_attribute_enum = 38;
pub const CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_MULTIPROCESSOR: CUdevice_attribute_enum = 39;
pub const CU_DEVICE_ATTRIBUTE_ASYNC_ENGINE_COUNT: CUdevice_attribute_enum = 40;
pub const CU_DEVICE_ATTRIBUTE_UNIFIED_ADDRESSING: CUdevice_attribute_enum = 41;
pub const CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE1D_LAYERED_WIDTH: CUdevice_attribute_enum = 42;
pub const CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE1D_LAYERED_LAYERS: CUdevice_attribute_enum = 43;
pub const CU_DEVICE_ATTRIBUTE_CAN_TEX2D_GATHER: CUdevice_attribute_enum = 44;
pub const CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE2D_GATHER_WIDTH: CUdevice_attribute_enum = 45;
pub const CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE2D_GATHER_HEIGHT: CUdevice_attribute_enum = 46;
pub const CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE3D_WIDTH_ALTERNATE: CUdevice_attribute_enum = 47;
pub const CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE3D_HEIGHT_ALTERNATE: CUdevice_attribute_enum = 48;
pub const CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE3D_DEPTH_ALTERNATE: CUdevice_attribute_enum = 49;
pub const CU_DEVICE_ATTRIBUTE_PCI_DOMAIN_ID: CUdevice_attribute_enum = 50;
pub const CU_DEVICE_ATTRIBUTE_TEXTURE_PITCH_ALIGNMENT: CUdevice_attribute_enum = 51;
pub const CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURECUBEMAP_WIDTH: CUdevice_attribute_enum = 52;
pub const CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURECUBEMAP_LAYERED_WIDTH: CUdevice_attribute_enum = 53;
pub const CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURECUBEMAP_LAYERED_LAYERS: CUdevice_attribute_enum = 54;
pub const CU_DEVICE_ATTRIBUTE_MAXIMUM_SURFACE1D_WIDTH: CUdevice_attribute_enum = 55;
pub const CU_DEVICE_ATTRIBUTE_MAXIMUM_SURFACE2D_WIDTH: CUdevice_attribute_enum = 56;
pub const CU_DEVICE_ATTRIBUTE_MAXIMUM_SURFACE2D_HEIGHT: CUdevice_attribute_enum = 57;
pub const CU_DEVICE_ATTRIBUTE_MAXIMUM_SURFACE3D_WIDTH: CUdevice_attribute_enum = 58;
pub const CU_DEVICE_ATTRIBUTE_MAXIMUM_SURFACE3D_HEIGHT: CUdevice_attribute_enum = 59;
pub const CU_DEVICE_ATTRIBUTE_MAXIMUM_SURFACE3D_DEPTH: CUdevice_attribute_enum = 60;
pub const CU_DEVICE_ATTRIBUTE_MAXIMUM_SURFACE1D_LAYERED_WIDTH: CUdevice_attribute_enum = 61;
pub const CU_DEVICE_ATTRIBUTE_MAXIMUM_SURFACE1D_LAYERED_LAYERS: CUdevice_attribute_enum = 62;
pub const CU_DEVICE_ATTRIBUTE_MAXIMUM_SURFACE2D_LAYERED_WIDTH: CUdevice_attribute_enum = 63;
pub const CU_DEVICE_ATTRIBUTE_MAXIMUM_SURFACE2D_LAYERED_HEIGHT: CUdevice_attribute_enum = 64;
pub const CU_DEVICE_ATTRIBUTE_MAXIMUM_SURFACE2D_LAYERED_LAYERS: CUdevice_attribute_enum = 65;
pub const CU_DEVICE_ATTRIBUTE_MAXIMUM_SURFACECUBEMAP_WIDTH: CUdevice_attribute_enum = 66;
pub const CU_DEVICE_ATTRIBUTE_MAXIMUM_SURFACECUBEMAP_LAYERED_WIDTH: CUdevice_attribute_enum = 67;
pub const CU_DEVICE_ATTRIBUTE_MAXIMUM_SURFACECUBEMAP_LAYERED_LAYERS: CUdevice_attribute_enum = 68;
pub const CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE1D_LINEAR_WIDTH: CUdevice_attribute_enum = 69;
pub const CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE2D_LINEAR_WIDTH: CUdevice_attribute_enum = 70;
pub const CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE2D_LINEAR_HEIGHT: CUdevice_attribute_enum = 71;
pub const CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE2D_LINEAR_PITCH: CUdevice_attribute_enum = 72;
pub const CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE2D_MIPMAPPED_WIDTH: CUdevice_attribute_enum = 73;
pub const CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE2D_MIPMAPPED_HEIGHT: CUdevice_attribute_enum = 74;
pub const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR: CUdevice_attribute_enum = 75;
pub const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR: CUdevice_attribute_enum = 76;
pub const CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE1D_MIPMAPPED_WIDTH: CUdevice_attribute_enum = 77;
pub const CU_DEVICE_ATTRIBUTE_STREAM_PRIORITIES_SUPPORTED: CUdevice_attribute_enum = 78;
pub const CU_DEVICE_ATTRIBUTE_GLOBAL_L1_CACHE_SUPPORTED: CUdevice_attribute_enum = 79;
pub const CU_DEVICE_ATTRIBUTE_LOCAL_L1_CACHE_SUPPORTED: CUdevice_attribute_enum = 80;
pub const CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_MULTIPROCESSOR: CUdevice_attribute_enum = 81;
pub const CU_DEVICE_ATTRIBUTE_MAX_REGISTERS_PER_MULTIPROCESSOR: CUdevice_attribute_enum = 82;
pub const CU_DEVICE_ATTRIBUTE_MANAGED_MEMORY: CUdevice_attribute_enum = 83;
pub const CU_DEVICE_ATTRIBUTE_MULTI_GPU_BOARD: CUdevice_attribute_enum = 84;
pub const CU_DEVICE_ATTRIBUTE_MULTI_GPU_BOARD_GROUP_ID: CUdevice_attribute_enum = 85;
pub const CU_DEVICE_ATTRIBUTE_HOST_NATIVE_ATOMIC_SUPPORTED: CUdevice_attribute_enum = 86;
pub const CU_DEVICE_ATTRIBUTE_SINGLE_TO_DOUBLE_PRECISION_PERF_RATIO: CUdevice_attribute_enum = 87;
pub const CU_DEVICE_ATTRIBUTE_PAGEABLE_MEMORY_ACCESS: CUdevice_attribute_enum = 88;
pub const CU_DEVICE_ATTRIBUTE_CONCURRENT_MANAGED_ACCESS: CUdevice_attribute_enum = 89;
pub const CU_DEVICE_ATTRIBUTE_COMPUTE_PREEMPTION_SUPPORTED: CUdevice_attribute_enum = 90;
pub const CU_DEVICE_ATTRIBUTE_CAN_USE_HOST_POINTER_FOR_REGISTERED_MEM: CUdevice_attribute_enum = 91;
pub const CU_DEVICE_ATTRIBUTE_CAN_USE_STREAM_MEM_OPS_V1: CUdevice_attribute_enum = 92;
pub const CU_DEVICE_ATTRIBUTE_CAN_USE_64_BIT_STREAM_MEM_OPS_V1: CUdevice_attribute_enum = 93;
pub const CU_DEVICE_ATTRIBUTE_CAN_USE_STREAM_WAIT_VALUE_NOR_V1: CUdevice_attribute_enum = 94;
pub const CU_DEVICE_ATTRIBUTE_COOPERATIVE_LAUNCH: CUdevice_attribute_enum = 95;
pub const CU_DEVICE_ATTRIBUTE_COOPERATIVE_MULTI_DEVICE_LAUNCH: CUdevice_attribute_enum = 96;
pub const CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN: CUdevice_attribute_enum = 97;
pub const CU_DEVICE_ATTRIBUTE_CAN_FLUSH_REMOTE_WRITES: CUdevice_attribute_enum = 98;
pub const CU_DEVICE_ATTRIBUTE_HOST_REGISTER_SUPPORTED: CUdevice_attribute_enum = 99;
pub const CU_DEVICE_ATTRIBUTE_PAGEABLE_MEMORY_ACCESS_USES_HOST_PAGE_TABLES:
    CUdevice_attribute_enum = 100;
pub const CU_DEVICE_ATTRIBUTE_DIRECT_MANAGED_MEM_ACCESS_FROM_HOST: CUdevice_attribute_enum = 101;
pub const CU_DEVICE_ATTRIBUTE_VIRTUAL_ADDRESS_MANAGEMENT_SUPPORTED: CUdevice_attribute_enum = 102;
pub const CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED: CUdevice_attribute_enum = 102;
pub const CU_DEVICE_ATTRIBUTE_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR_SUPPORTED: CUdevice_attribute_enum =
    103;
pub const CU_DEVICE_ATTRIBUTE_HANDLE_TYPE_WIN32_HANDLE_SUPPORTED: CUdevice_attribute_enum = 104;
pub const CU_DEVICE_ATTRIBUTE_HANDLE_TYPE_WIN32_KMT_HANDLE_SUPPORTED: CUdevice_attribute_enum = 105;
pub const CU_DEVICE_ATTRIBUTE_MAX_BLOCKS_PER_MULTIPROCESSOR: CUdevice_attribute_enum = 106;
pub const CU_DEVICE_ATTRIBUTE_GENERIC_COMPRESSION_SUPPORTED: CUdevice_attribute_enum = 107;
pub const CU_DEVICE_ATTRIBUTE_MAX_PERSISTING_L2_CACHE_SIZE: CUdevice_attribute_enum = 108;
pub const CU_DEVICE_ATTRIBUTE_MAX_ACCESS_POLICY_WINDOW_SIZE: CUdevice_attribute_enum = 109;
pub const CU_DEVICE_ATTRIBUTE_GPU_DIRECT_RDMA_WITH_CUDA_VMM_SUPPORTED: CUdevice_attribute_enum =
    110;
pub const CU_DEVICE_ATTRIBUTE_RESERVED_SHARED_MEMORY_PER_BLOCK: CUdevice_attribute_enum = 111;
pub const CU_DEVICE_ATTRIBUTE_SPARSE_CUDA_ARRAY_SUPPORTED: CUdevice_attribute_enum = 112;
pub const CU_DEVICE_ATTRIBUTE_READ_ONLY_HOST_REGISTER_SUPPORTED: CUdevice_attribute_enum = 113;
pub const CU_DEVICE_ATTRIBUTE_TIMELINE_SEMAPHORE_INTEROP_SUPPORTED: CUdevice_attribute_enum = 114;
pub const CU_DEVICE_ATTRIBUTE_MEMORY_POOLS_SUPPORTED: CUdevice_attribute_enum = 115;
pub const CU_DEVICE_ATTRIBUTE_GPU_DIRECT_RDMA_SUPPORTED: CUdevice_attribute_enum = 116;
pub const CU_DEVICE_ATTRIBUTE_GPU_DIRECT_RDMA_FLUSH_WRITES_OPTIONS: CUdevice_attribute_enum = 117;
pub const CU_DEVICE_ATTRIBUTE_GPU_DIRECT_RDMA_WRITES_ORDERING: CUdevice_attribute_enum = 118;
pub const CU_DEVICE_ATTRIBUTE_MEMPOOL_SUPPORTED_HANDLE_TYPES: CUdevice_attribute_enum = 119;
pub const CU_DEVICE_ATTRIBUTE_CLUSTER_LAUNCH: CUdevice_attribute_enum = 120;
pub const CU_DEVICE_ATTRIBUTE_DEFERRED_MAPPING_CUDA_ARRAY_SUPPORTED: CUdevice_attribute_enum = 121;
pub const CU_DEVICE_ATTRIBUTE_CAN_USE_64_BIT_STREAM_MEM_OPS: CUdevice_attribute_enum = 122;
pub const CU_DEVICE_ATTRIBUTE_CAN_USE_STREAM_WAIT_VALUE_NOR: CUdevice_attribute_enum = 123;
pub const CU_DEVICE_ATTRIBUTE_DMA_BUF_SUPPORTED: CUdevice_attribute_enum = 124;
pub const CU_DEVICE_ATTRIBUTE_IPC_EVENT_SUPPORTED: CUdevice_attribute_enum = 125;
pub const CU_DEVICE_ATTRIBUTE_MEM_SYNC_DOMAIN_COUNT: CUdevice_attribute_enum = 126;
pub const CU_DEVICE_ATTRIBUTE_TENSOR_MAP_ACCESS_SUPPORTED: CUdevice_attribute_enum = 127;
pub const CU_DEVICE_ATTRIBUTE_HANDLE_TYPE_FABRIC_SUPPORTED: CUdevice_attribute_enum = 128;
pub const CU_DEVICE_ATTRIBUTE_UNIFIED_FUNCTION_POINTERS: CUdevice_attribute_enum = 129;
pub const CU_DEVICE_ATTRIBUTE_NUMA_CONFIG: CUdevice_attribute_enum = 130;
pub const CU_DEVICE_ATTRIBUTE_NUMA_ID: CUdevice_attribute_enum = 131;
pub const CU_DEVICE_ATTRIBUTE_MULTICAST_SUPPORTED: CUdevice_attribute_enum = 132;
pub const CU_DEVICE_ATTRIBUTE_MPS_ENABLED: CUdevice_attribute_enum = 133;
pub const CU_DEVICE_ATTRIBUTE_HOST_NUMA_ID: CUdevice_attribute_enum = 134;
pub const CU_DEVICE_ATTRIBUTE_D3D12_CIG_SUPPORTED: CUdevice_attribute_enum = 135;
pub const CU_DEVICE_ATTRIBUTE_MEM_DECOMPRESS_ALGORITHM_MASK: CUdevice_attribute_enum = 136;
pub const CU_DEVICE_ATTRIBUTE_MEM_DECOMPRESS_MAXIMUM_LENGTH: CUdevice_attribute_enum = 137;
pub const CU_DEVICE_ATTRIBUTE_VULKAN_CIG_SUPPORTED: CUdevice_attribute_enum = 138;
pub const CU_DEVICE_ATTRIBUTE_GPU_PCI_DEVICE_ID: CUdevice_attribute_enum = 139;
pub const CU_DEVICE_ATTRIBUTE_GPU_PCI_SUBSYSTEM_ID: CUdevice_attribute_enum = 140;
pub const CU_DEVICE_ATTRIBUTE_HOST_NUMA_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED:
    CUdevice_attribute_enum = 141;
pub const CU_DEVICE_ATTRIBUTE_HOST_NUMA_MEMORY_POOLS_SUPPORTED: CUdevice_attribute_enum = 142;
pub const CU_DEVICE_ATTRIBUTE_HOST_NUMA_MULTINODE_IPC_SUPPORTED: CUdevice_attribute_enum = 143;
pub const CU_DEVICE_ATTRIBUTE_HOST_MEMORY_POOLS_SUPPORTED: CUdevice_attribute_enum = 144;
pub const CU_DEVICE_ATTRIBUTE_HOST_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED: CUdevice_attribute_enum =
    145;
pub const CU_DEVICE_ATTRIBUTE_HOST_ALLOC_DMA_BUF_SUPPORTED: CUdevice_attribute_enum = 146;
pub const CU_DEVICE_ATTRIBUTE_ONLY_PARTIAL_HOST_NATIVE_ATOMIC_SUPPORTED: CUdevice_attribute_enum =
    147;
pub const CU_DEVICE_ATTRIBUTE_ATOMIC_REDUCTION_SUPPORTED: CUdevice_attribute_enum = 148;
pub const CU_DEVICE_ATTRIBUTE_LOCALITY_DOMAIN_COUNT: CUdevice_attribute_enum = 149;
pub const CU_DEVICE_ATTRIBUTE_MAX_OVERSIZED_SHARED_MEMORY_PER_BLOCK: CUdevice_attribute_enum = 150;
pub const CU_DEVICE_ATTRIBUTE_D3D12_CIG_STREAMS_SUPPORTED: CUdevice_attribute_enum = 151;
pub const CU_DEVICE_ATTRIBUTE_DMA_BUF_MMAP_SUPPORTED: CUdevice_attribute_enum = 152;
pub const CU_DEVICE_ATTRIBUTE_LOGICAL_ENDPOINT_UNICAST_SUPPORTED: CUdevice_attribute_enum = 153;
pub const CU_DEVICE_ATTRIBUTE_LOGICAL_ENDPOINT_MULTICAST_SUPPORTED: CUdevice_attribute_enum = 154;
pub const CU_DEVICE_ATTRIBUTE_LOGICAL_ENDPOINT_COUNTED_OPS_SUPPORTED: CUdevice_attribute_enum = 155;
pub const CU_DEVICE_ATTRIBUTE_LOGICAL_ENDPOINT_UNICAST_ACCESS_ON_OWNER_DEVICE_SUPPORTED:
    CUdevice_attribute_enum = 156;
pub const CU_DEVICE_ATTRIBUTE_LOCALITY_DOMAIN_MULTIPROCESSOR_COUNT: CUdevice_attribute_enum = 157;
pub const CU_DEVICE_ATTRIBUTE_LOGICAL_ENDPOINT_SUPPORTED_HANDLE_TYPES: CUdevice_attribute_enum =
    158;
pub const CU_DEVICE_ATTRIBUTE_GPU_DIRECT_RDMA_WITH_LOCALIZED_MEMORY_SUPPORTED:
    CUdevice_attribute_enum = 161;
pub const CU_DEVICE_ATTRIBUTE_MAX: CUdevice_attribute_enum = 162;
pub type CUdevice_attribute_enum = ::std::os::raw::c_int;
pub use self::CUdevice_attribute_enum as CUdevice_attribute;
pub const CU_ACCESS_PROPERTY_NORMAL: CUaccessProperty_enum = 0;
pub const CU_ACCESS_PROPERTY_STREAMING: CUaccessProperty_enum = 1;
pub const CU_ACCESS_PROPERTY_PERSISTING: CUaccessProperty_enum = 2;
pub type CUaccessProperty_enum = ::std::os::raw::c_int;
pub use self::CUaccessProperty_enum as CUaccessProperty;
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUaccessPolicyWindow_st {
    pub base_ptr: *mut ::std::os::raw::c_void,
    pub num_bytes: usize,
    pub hitRatio: f32,
    pub hitProp: CUaccessProperty,
    pub missProp: CUaccessProperty,
}
impl Default for CUaccessPolicyWindow_st {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
pub type CUaccessPolicyWindow_v1 = CUaccessPolicyWindow_st;
pub type CUaccessPolicyWindow = CUaccessPolicyWindow_v1;
pub const CU_GRAPH_NODE_TYPE_KERNEL: CUgraphNodeType_enum = 0;
pub const CU_GRAPH_NODE_TYPE_MEMCPY: CUgraphNodeType_enum = 1;
pub const CU_GRAPH_NODE_TYPE_MEMSET: CUgraphNodeType_enum = 2;
pub const CU_GRAPH_NODE_TYPE_HOST: CUgraphNodeType_enum = 3;
pub const CU_GRAPH_NODE_TYPE_GRAPH: CUgraphNodeType_enum = 4;
pub const CU_GRAPH_NODE_TYPE_EMPTY: CUgraphNodeType_enum = 5;
pub const CU_GRAPH_NODE_TYPE_WAIT_EVENT: CUgraphNodeType_enum = 6;
pub const CU_GRAPH_NODE_TYPE_EVENT_RECORD: CUgraphNodeType_enum = 7;
pub const CU_GRAPH_NODE_TYPE_EXT_SEMAS_SIGNAL: CUgraphNodeType_enum = 8;
pub const CU_GRAPH_NODE_TYPE_EXT_SEMAS_WAIT: CUgraphNodeType_enum = 9;
pub const CU_GRAPH_NODE_TYPE_MEM_ALLOC: CUgraphNodeType_enum = 10;
pub const CU_GRAPH_NODE_TYPE_MEM_FREE: CUgraphNodeType_enum = 11;
pub const CU_GRAPH_NODE_TYPE_BATCH_MEM_OP: CUgraphNodeType_enum = 12;
pub const CU_GRAPH_NODE_TYPE_CONDITIONAL: CUgraphNodeType_enum = 13;
pub const CU_GRAPH_NODE_TYPE_RESERVED_16: CUgraphNodeType_enum = 16;
pub type CUgraphNodeType_enum = ::std::os::raw::c_int;
pub use self::CUgraphNodeType_enum as CUgraphNodeType;
pub const CU_SYNC_POLICY_AUTO: CUsynchronizationPolicy_enum = 1;
pub const CU_SYNC_POLICY_SPIN: CUsynchronizationPolicy_enum = 2;
pub const CU_SYNC_POLICY_YIELD: CUsynchronizationPolicy_enum = 3;
pub const CU_SYNC_POLICY_BLOCKING_SYNC: CUsynchronizationPolicy_enum = 4;
pub type CUsynchronizationPolicy_enum = ::std::os::raw::c_int;
pub use self::CUsynchronizationPolicy_enum as CUsynchronizationPolicy;
pub const CU_CLUSTER_SCHEDULING_POLICY_DEFAULT: CUclusterSchedulingPolicy_enum = 0;
pub const CU_CLUSTER_SCHEDULING_POLICY_SPREAD: CUclusterSchedulingPolicy_enum = 1;
pub const CU_CLUSTER_SCHEDULING_POLICY_LOAD_BALANCING: CUclusterSchedulingPolicy_enum = 2;
pub const CU_CLUSTER_SCHEDULING_POLICY_RUBIN_DSMEM_LOCALITY: CUclusterSchedulingPolicy_enum = 3;
pub type CUclusterSchedulingPolicy_enum = ::std::os::raw::c_int;
pub use self::CUclusterSchedulingPolicy_enum as CUclusterSchedulingPolicy;
pub const CU_LAUNCH_MEM_SYNC_DOMAIN_DEFAULT: CUlaunchMemSyncDomain_enum = 0;
pub const CU_LAUNCH_MEM_SYNC_DOMAIN_REMOTE: CUlaunchMemSyncDomain_enum = 1;
pub type CUlaunchMemSyncDomain_enum = ::std::os::raw::c_int;
pub use self::CUlaunchMemSyncDomain_enum as CUlaunchMemSyncDomain;
#[repr(C)]
#[derive(Debug, Default, Copy, Clone)]
pub struct CUlaunchMemSyncDomainMap_st {
    pub default_: ::std::os::raw::c_uchar,
    pub remote: ::std::os::raw::c_uchar,
}
pub type CUlaunchMemSyncDomainMap = CUlaunchMemSyncDomainMap_st;
pub const CU_LAUNCH_PORTABLE_CLUSTER_MODE_DEFAULT: CUlaunchAttributePortableClusterMode_enum = 0;
pub const CU_LAUNCH_PORTABLE_CLUSTER_MODE_REQUIRE_PORTABLE:
    CUlaunchAttributePortableClusterMode_enum = 1;
pub const CU_LAUNCH_PORTABLE_CLUSTER_MODE_ALLOW_NON_PORTABLE:
    CUlaunchAttributePortableClusterMode_enum = 2;
pub type CUlaunchAttributePortableClusterMode_enum = ::std::os::raw::c_int;
pub use self::CUlaunchAttributePortableClusterMode_enum as CUlaunchAttributePortableClusterMode;
pub const CU_SHARED_MEMORY_MODE_DEFAULT: CUsharedMemoryMode_enum = 0;
pub const CU_SHARED_MEMORY_MODE_REQUIRE_PORTABLE: CUsharedMemoryMode_enum = 1;
pub const CU_SHARED_MEMORY_MODE_ALLOW_NON_PORTABLE: CUsharedMemoryMode_enum = 2;
pub const CU_SHARED_MEMORY_MODE_ALLOW_OVERSIZED_SHARED_MEMORY: CUsharedMemoryMode_enum = 3;
pub const CU_SHARED_MEMORY_MODE_PREFER_OVERSIZED_SHARED_MEMORY: CUsharedMemoryMode_enum = 4;
pub type CUsharedMemoryMode_enum = ::std::os::raw::c_int;
pub use self::CUsharedMemoryMode_enum as CUsharedMemoryMode;
pub const CU_LAUNCH_ATTRIBUTE_IGNORE: CUlaunchAttributeID_enum = 0;
pub const CU_LAUNCH_ATTRIBUTE_ACCESS_POLICY_WINDOW: CUlaunchAttributeID_enum = 1;
pub const CU_LAUNCH_ATTRIBUTE_COOPERATIVE: CUlaunchAttributeID_enum = 2;
pub const CU_LAUNCH_ATTRIBUTE_SYNCHRONIZATION_POLICY: CUlaunchAttributeID_enum = 3;
pub const CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION: CUlaunchAttributeID_enum = 4;
pub const CU_LAUNCH_ATTRIBUTE_CLUSTER_SCHEDULING_POLICY_PREFERENCE: CUlaunchAttributeID_enum = 5;
pub const CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION: CUlaunchAttributeID_enum = 6;
pub const CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_EVENT: CUlaunchAttributeID_enum = 7;
pub const CU_LAUNCH_ATTRIBUTE_PRIORITY: CUlaunchAttributeID_enum = 8;
pub const CU_LAUNCH_ATTRIBUTE_MEM_SYNC_DOMAIN_MAP: CUlaunchAttributeID_enum = 9;
pub const CU_LAUNCH_ATTRIBUTE_MEM_SYNC_DOMAIN: CUlaunchAttributeID_enum = 10;
pub const CU_LAUNCH_ATTRIBUTE_PREFERRED_CLUSTER_DIMENSION: CUlaunchAttributeID_enum = 11;
pub const CU_LAUNCH_ATTRIBUTE_LAUNCH_COMPLETION_EVENT: CUlaunchAttributeID_enum = 12;
pub const CU_LAUNCH_ATTRIBUTE_DEVICE_UPDATABLE_KERNEL_NODE: CUlaunchAttributeID_enum = 13;
pub const CU_LAUNCH_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT: CUlaunchAttributeID_enum = 14;
pub const CU_LAUNCH_ATTRIBUTE_NVLINK_UTIL_CENTRIC_SCHEDULING: CUlaunchAttributeID_enum = 16;
pub const CU_LAUNCH_ATTRIBUTE_PORTABLE_CLUSTER_SIZE_MODE: CUlaunchAttributeID_enum = 17;
pub const CU_LAUNCH_ATTRIBUTE_SHARED_MEMORY_MODE: CUlaunchAttributeID_enum = 18;
pub type CUlaunchAttributeID_enum = ::std::os::raw::c_int;
pub use self::CUlaunchAttributeID_enum as CUlaunchAttributeID;
#[repr(C)]
#[derive(Copy, Clone)]
pub union CUlaunchAttributeValue_union {
    pub pad: [::std::os::raw::c_char; 64usize],
    pub accessPolicyWindow: CUaccessPolicyWindow,
    pub cooperative: ::std::os::raw::c_int,
    pub syncPolicy: CUsynchronizationPolicy,
    pub clusterDim: CUlaunchAttributeValue_union__bindgen_ty_1,
    pub clusterSchedulingPolicyPreference: CUclusterSchedulingPolicy,
    pub programmaticStreamSerializationAllowed: ::std::os::raw::c_int,
    pub programmaticEvent: CUlaunchAttributeValue_union__bindgen_ty_2,
    pub launchCompletionEvent: CUlaunchAttributeValue_union__bindgen_ty_3,
    pub priority: ::std::os::raw::c_int,
    pub memSyncDomainMap: CUlaunchMemSyncDomainMap,
    pub memSyncDomain: CUlaunchMemSyncDomain,
    pub preferredClusterDim: CUlaunchAttributeValue_union__bindgen_ty_4,
    pub deviceUpdatableKernelNode: CUlaunchAttributeValue_union__bindgen_ty_5,
    pub sharedMemCarveout: ::std::os::raw::c_uint,
    pub nvlinkUtilCentricScheduling: ::std::os::raw::c_uint,
    pub portableClusterSizeMode: CUlaunchAttributePortableClusterMode,
    pub sharedMemoryMode: CUsharedMemoryMode,
}
#[repr(C)]
#[derive(Debug, Default, Copy, Clone)]
pub struct CUlaunchAttributeValue_union__bindgen_ty_1 {
    pub x: ::std::os::raw::c_uint,
    pub y: ::std::os::raw::c_uint,
    pub z: ::std::os::raw::c_uint,
}
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUlaunchAttributeValue_union__bindgen_ty_2 {
    pub event: CUevent,
    pub flags: ::std::os::raw::c_int,
    pub triggerAtBlockStart: ::std::os::raw::c_int,
}
impl Default for CUlaunchAttributeValue_union__bindgen_ty_2 {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUlaunchAttributeValue_union__bindgen_ty_3 {
    pub event: CUevent,
    pub flags: ::std::os::raw::c_int,
}
impl Default for CUlaunchAttributeValue_union__bindgen_ty_3 {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
#[repr(C)]
#[derive(Debug, Default, Copy, Clone)]
pub struct CUlaunchAttributeValue_union__bindgen_ty_4 {
    pub x: ::std::os::raw::c_uint,
    pub y: ::std::os::raw::c_uint,
    pub z: ::std::os::raw::c_uint,
}
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUlaunchAttributeValue_union__bindgen_ty_5 {
    pub deviceUpdatable: ::std::os::raw::c_int,
    pub devNode: CUgraphDeviceNode,
}
impl Default for CUlaunchAttributeValue_union__bindgen_ty_5 {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
impl Default for CUlaunchAttributeValue_union {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
pub type CUlaunchAttributeValue = CUlaunchAttributeValue_union;
pub use self::CUlaunchAttributeID as CUstreamAttrID;
pub type CUstreamAttrValue_v1 = CUlaunchAttributeValue;
pub type CUstreamAttrValue = CUstreamAttrValue_v1;
pub const CUPTI_SUCCESS: CUptiResult = 0;
pub const CUPTI_ERROR_INVALID_PARAMETER: CUptiResult = 1;
pub const CUPTI_ERROR_INVALID_DEVICE: CUptiResult = 2;
pub const CUPTI_ERROR_INVALID_CONTEXT: CUptiResult = 3;
pub const CUPTI_ERROR_INVALID_EVENT_DOMAIN_ID: CUptiResult = 4;
pub const CUPTI_ERROR_INVALID_EVENT_ID: CUptiResult = 5;
pub const CUPTI_ERROR_INVALID_EVENT_NAME: CUptiResult = 6;
pub const CUPTI_ERROR_INVALID_OPERATION: CUptiResult = 7;
pub const CUPTI_ERROR_OUT_OF_MEMORY: CUptiResult = 8;
pub const CUPTI_ERROR_HARDWARE: CUptiResult = 9;
pub const CUPTI_ERROR_PARAMETER_SIZE_NOT_SUFFICIENT: CUptiResult = 10;
pub const CUPTI_ERROR_API_NOT_IMPLEMENTED: CUptiResult = 11;
pub const CUPTI_ERROR_MAX_LIMIT_REACHED: CUptiResult = 12;
pub const CUPTI_ERROR_NOT_READY: CUptiResult = 13;
pub const CUPTI_ERROR_NOT_COMPATIBLE: CUptiResult = 14;
pub const CUPTI_ERROR_NOT_INITIALIZED: CUptiResult = 15;
pub const CUPTI_ERROR_INVALID_METRIC_ID: CUptiResult = 16;
pub const CUPTI_ERROR_INVALID_METRIC_NAME: CUptiResult = 17;
pub const CUPTI_ERROR_QUEUE_EMPTY: CUptiResult = 18;
pub const CUPTI_ERROR_INVALID_HANDLE: CUptiResult = 19;
pub const CUPTI_ERROR_INVALID_STREAM: CUptiResult = 20;
pub const CUPTI_ERROR_INVALID_KIND: CUptiResult = 21;
pub const CUPTI_ERROR_INVALID_EVENT_VALUE: CUptiResult = 22;
pub const CUPTI_ERROR_DISABLED: CUptiResult = 23;
pub const CUPTI_ERROR_INVALID_MODULE: CUptiResult = 24;
pub const CUPTI_ERROR_INVALID_METRIC_VALUE: CUptiResult = 25;
pub const CUPTI_ERROR_HARDWARE_BUSY: CUptiResult = 26;
pub const CUPTI_ERROR_NOT_SUPPORTED: CUptiResult = 27;
pub const CUPTI_ERROR_UM_PROFILING_NOT_SUPPORTED: CUptiResult = 28;
pub const CUPTI_ERROR_UM_PROFILING_NOT_SUPPORTED_ON_DEVICE: CUptiResult = 29;
pub const CUPTI_ERROR_UM_PROFILING_NOT_SUPPORTED_ON_NON_P2P_DEVICES: CUptiResult = 30;
pub const CUPTI_ERROR_UM_PROFILING_NOT_SUPPORTED_WITH_MPS: CUptiResult = 31;
pub const CUPTI_ERROR_CDP_TRACING_NOT_SUPPORTED: CUptiResult = 32;
pub const CUPTI_ERROR_VIRTUALIZED_DEVICE_NOT_SUPPORTED: CUptiResult = 33;
pub const CUPTI_ERROR_CUDA_COMPILER_NOT_COMPATIBLE: CUptiResult = 34;
pub const CUPTI_ERROR_INSUFFICIENT_PRIVILEGES: CUptiResult = 35;
pub const CUPTI_ERROR_OLD_PROFILER_API_INITIALIZED: CUptiResult = 36;
pub const CUPTI_ERROR_OPENACC_UNDEFINED_ROUTINE: CUptiResult = 37;
pub const CUPTI_ERROR_LEGACY_PROFILER_NOT_SUPPORTED: CUptiResult = 38;
pub const CUPTI_ERROR_MULTIPLE_SUBSCRIBERS_NOT_SUPPORTED: CUptiResult = 39;
pub const CUPTI_ERROR_VIRTUALIZED_DEVICE_INSUFFICIENT_PRIVILEGES: CUptiResult = 40;
pub const CUPTI_ERROR_CONFIDENTIAL_COMPUTING_NOT_SUPPORTED: CUptiResult = 41;
pub const CUPTI_ERROR_CMP_DEVICE_NOT_SUPPORTED: CUptiResult = 42;
pub const CUPTI_ERROR_MIG_DEVICE_NOT_SUPPORTED: CUptiResult = 43;
pub const CUPTI_ERROR_SLI_DEVICE_NOT_SUPPORTED: CUptiResult = 44;
pub const CUPTI_ERROR_WSL_DEVICE_NOT_SUPPORTED: CUptiResult = 45;
pub const CUPTI_ERROR_INVALID_CHIP_NAME: CUptiResult = 46;
pub const CUPTI_ERROR_HES_TRACE_NOT_SUPPORTED_ON_MPS: CUptiResult = 47;
pub const CUPTI_ERROR_UNKNOWN: CUptiResult = 999;
pub const CUPTI_ERROR_FORCE_INT: CUptiResult = 2147483647;
pub type CUptiResult = ::std::os::raw::c_int;
pub const CUPTI_API_ENTER: CUpti_ApiCallbackSite = 0;
pub const CUPTI_API_EXIT: CUpti_ApiCallbackSite = 1;
pub const CUPTI_API_CBSITE_FORCE_INT: CUpti_ApiCallbackSite = 2147483647;
pub type CUpti_ApiCallbackSite = ::std::os::raw::c_int;
pub const CUPTI_CB_DOMAIN_INVALID: CUpti_CallbackDomain = 0;
pub const CUPTI_CB_DOMAIN_DRIVER_API: CUpti_CallbackDomain = 1;
pub const CUPTI_CB_DOMAIN_RUNTIME_API: CUpti_CallbackDomain = 2;
pub const CUPTI_CB_DOMAIN_RESOURCE: CUpti_CallbackDomain = 3;
pub const CUPTI_CB_DOMAIN_SYNCHRONIZE: CUpti_CallbackDomain = 4;
pub const CUPTI_CB_DOMAIN_NVTX: CUpti_CallbackDomain = 5;
pub const CUPTI_CB_DOMAIN_STATE: CUpti_CallbackDomain = 6;
pub const CUPTI_CB_DOMAIN_SIZE: CUpti_CallbackDomain = 7;
pub const CUPTI_CB_DOMAIN_FORCE_INT: CUpti_CallbackDomain = 2147483647;
pub type CUpti_CallbackDomain = ::std::os::raw::c_int;
pub const CUPTI_CBID_RESOURCE_INVALID: CUpti_CallbackIdResource = 0;
pub const CUPTI_CBID_RESOURCE_CONTEXT_CREATED: CUpti_CallbackIdResource = 1;
pub const CUPTI_CBID_RESOURCE_CONTEXT_DESTROY_STARTING: CUpti_CallbackIdResource = 2;
pub const CUPTI_CBID_RESOURCE_STREAM_CREATED: CUpti_CallbackIdResource = 3;
pub const CUPTI_CBID_RESOURCE_STREAM_DESTROY_STARTING: CUpti_CallbackIdResource = 4;
pub const CUPTI_CBID_RESOURCE_CU_INIT_FINISHED: CUpti_CallbackIdResource = 5;
pub const CUPTI_CBID_RESOURCE_MODULE_LOADED: CUpti_CallbackIdResource = 6;
pub const CUPTI_CBID_RESOURCE_MODULE_UNLOAD_STARTING: CUpti_CallbackIdResource = 7;
pub const CUPTI_CBID_RESOURCE_MODULE_PROFILED: CUpti_CallbackIdResource = 8;
pub const CUPTI_CBID_RESOURCE_GRAPH_CREATED: CUpti_CallbackIdResource = 9;
pub const CUPTI_CBID_RESOURCE_GRAPH_DESTROY_STARTING: CUpti_CallbackIdResource = 10;
pub const CUPTI_CBID_RESOURCE_GRAPH_CLONED: CUpti_CallbackIdResource = 11;
pub const CUPTI_CBID_RESOURCE_GRAPHNODE_CREATE_STARTING: CUpti_CallbackIdResource = 12;
pub const CUPTI_CBID_RESOURCE_GRAPHNODE_CREATED: CUpti_CallbackIdResource = 13;
pub const CUPTI_CBID_RESOURCE_GRAPHNODE_DESTROY_STARTING: CUpti_CallbackIdResource = 14;
pub const CUPTI_CBID_RESOURCE_GRAPHNODE_DEPENDENCY_CREATED: CUpti_CallbackIdResource = 15;
pub const CUPTI_CBID_RESOURCE_GRAPHNODE_DEPENDENCY_DESTROY_STARTING: CUpti_CallbackIdResource = 16;
pub const CUPTI_CBID_RESOURCE_GRAPHEXEC_CREATE_STARTING: CUpti_CallbackIdResource = 17;
pub const CUPTI_CBID_RESOURCE_GRAPHEXEC_CREATED: CUpti_CallbackIdResource = 18;
pub const CUPTI_CBID_RESOURCE_GRAPHEXEC_DESTROY_STARTING: CUpti_CallbackIdResource = 19;
pub const CUPTI_CBID_RESOURCE_GRAPHNODE_CLONED: CUpti_CallbackIdResource = 20;
pub const CUPTI_CBID_RESOURCE_STREAM_ATTRIBUTE_CHANGED: CUpti_CallbackIdResource = 21;
pub const CUPTI_CBID_RESOURCE_GRAPH_NODE_UPDATED: CUpti_CallbackIdResource = 22;
pub const CUPTI_CBID_RESOURCE_GRAPH_NODE_SET_PARAMS: CUpti_CallbackIdResource = 23;
pub const CUPTI_CBID_RESOURCE_SIZE: CUpti_CallbackIdResource = 24;
pub const CUPTI_CBID_RESOURCE_FORCE_INT: CUpti_CallbackIdResource = 2147483647;
pub type CUpti_CallbackIdResource = ::std::os::raw::c_int;
pub const CUPTI_CBID_SYNCHRONIZE_INVALID: CUpti_CallbackIdSync = 0;
pub const CUPTI_CBID_SYNCHRONIZE_STREAM_SYNCHRONIZED: CUpti_CallbackIdSync = 1;
pub const CUPTI_CBID_SYNCHRONIZE_CONTEXT_SYNCHRONIZED: CUpti_CallbackIdSync = 2;
pub const CUPTI_CBID_SYNCHRONIZE_SIZE: CUpti_CallbackIdSync = 3;
pub const CUPTI_CBID_SYNCHRONIZE_FORCE_INT: CUpti_CallbackIdSync = 2147483647;
pub type CUpti_CallbackIdSync = ::std::os::raw::c_int;
pub const CUPTI_CBID_STATE_INVALID: CUpti_CallbackIdState = 0;
pub const CUPTI_CBID_STATE_FATAL_ERROR: CUpti_CallbackIdState = 1;
pub const CUPTI_CBID_STATE_ERROR: CUpti_CallbackIdState = 2;
pub const CUPTI_CBID_STATE_WARNING: CUpti_CallbackIdState = 3;
pub const CUPTI_CBID_STATE_SIZE: CUpti_CallbackIdState = 4;
pub const CUPTI_CBID_STATE_FORCE_INT: CUpti_CallbackIdState = 2147483647;
pub type CUpti_CallbackIdState = ::std::os::raw::c_int;
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_CallbackData {
    pub callbackSite: CUpti_ApiCallbackSite,
    pub functionName: *const ::std::os::raw::c_char,
    pub functionParams: *const ::std::os::raw::c_void,
    pub functionReturnValue: *mut ::std::os::raw::c_void,
    pub symbolName: *const ::std::os::raw::c_char,
    pub context: CUcontext,
    pub contextUid: u32,
    pub correlationData: *mut u64,
    pub correlationId: u32,
}
impl Default for CUpti_CallbackData {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
#[repr(C)]
#[derive(Copy, Clone)]
pub struct CUpti_ResourceData {
    pub context: CUcontext,
    pub resourceHandle: CUpti_ResourceData__bindgen_ty_1,
    pub resourceDescriptor: *mut ::std::os::raw::c_void,
}
#[repr(C)]
#[derive(Copy, Clone)]
pub union CUpti_ResourceData__bindgen_ty_1 {
    pub stream: CUstream,
}
impl Default for CUpti_ResourceData__bindgen_ty_1 {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
impl Default for CUpti_ResourceData {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_ModuleResourceData {
    pub moduleId: u32,
    pub cubinSize: usize,
    pub pCubin: *const ::std::os::raw::c_char,
}
impl Default for CUpti_ModuleResourceData {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_GraphData {
    pub graph: CUgraph,
    pub originalGraph: CUgraph,
    pub node: CUgraphNode,
    pub originalNode: CUgraphNode,
    pub nodeType: CUgraphNodeType,
    pub dependency: CUgraphNode,
    pub graphExec: CUgraphExec,
}
impl Default for CUpti_GraphData {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_SynchronizeData {
    pub context: CUcontext,
    pub stream: CUstream,
}
impl Default for CUpti_SynchronizeData {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_NvtxData {
    pub functionName: *const ::std::os::raw::c_char,
    pub functionParams: *const ::std::os::raw::c_void,
    pub functionReturnValue: *const ::std::os::raw::c_void,
}
impl Default for CUpti_NvtxData {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_StreamAttrData {
    pub stream: CUstream,
    pub attr: CUstreamAttrID,
    pub value: *const CUstreamAttrValue,
}
impl Default for CUpti_StreamAttrData {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
#[repr(C)]
#[derive(Copy, Clone)]
pub struct CUpti_StateData {
    pub __bindgen_anon_1: CUpti_StateData__bindgen_ty_1,
}
#[repr(C)]
#[derive(Copy, Clone)]
pub union CUpti_StateData__bindgen_ty_1 {
    pub notification: CUpti_StateData__bindgen_ty_1__bindgen_ty_1,
}
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_StateData__bindgen_ty_1__bindgen_ty_1 {
    pub result: CUptiResult,
    pub message: *const ::std::os::raw::c_char,
}
impl Default for CUpti_StateData__bindgen_ty_1__bindgen_ty_1 {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
impl Default for CUpti_StateData__bindgen_ty_1 {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
impl Default for CUpti_StateData {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
pub type CUpti_CallbackId = u32;
pub type CUpti_CallbackFunc = ::std::option::Option<
    unsafe extern "C" fn(
        userdata: *mut ::std::os::raw::c_void,
        domain: CUpti_CallbackDomain,
        cbid: CUpti_CallbackId,
        cbdata: *const ::std::os::raw::c_void,
    ),
>;
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_Subscriber_st {
    _unused: [u8; 0],
}
pub type CUpti_SubscriberHandle = *mut CUpti_Subscriber_st;
pub type CUpti_DomainTable = *mut CUpti_CallbackDomain;
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_SubscriberParams {
    pub structSize: usize,
    pub subscriberName: *const ::std::os::raw::c_char,
    pub oldSubscriberName: *mut ::std::os::raw::c_char,
    pub oldSubscriberSize: usize,
    pub allowMultipleSubscribers: u8,
    pub padding: [u8; 7usize],
}
impl Default for CUpti_SubscriberParams {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
pub type CUpti_EventID = u32;
pub type CUpti_EventDomainID = u32;
pub type CUpti_EventGroup = *mut ::std::os::raw::c_void;
pub const CUPTI_DEVICE_ATTR_DEVICE_CLASS_TESLA: CUpti_DeviceAttributeDeviceClass = 0;
pub const CUPTI_DEVICE_ATTR_DEVICE_CLASS_QUADRO: CUpti_DeviceAttributeDeviceClass = 1;
pub const CUPTI_DEVICE_ATTR_DEVICE_CLASS_GEFORCE: CUpti_DeviceAttributeDeviceClass = 2;
pub const CUPTI_DEVICE_ATTR_DEVICE_CLASS_TEGRA: CUpti_DeviceAttributeDeviceClass = 3;
pub type CUpti_DeviceAttributeDeviceClass = ::std::os::raw::c_int;
pub const CUPTI_DEVICE_ATTR_MAX_EVENT_ID: CUpti_DeviceAttribute = 1;
pub const CUPTI_DEVICE_ATTR_MAX_EVENT_DOMAIN_ID: CUpti_DeviceAttribute = 2;
pub const CUPTI_DEVICE_ATTR_GLOBAL_MEMORY_BANDWIDTH: CUpti_DeviceAttribute = 3;
pub const CUPTI_DEVICE_ATTR_INSTRUCTION_PER_CYCLE: CUpti_DeviceAttribute = 4;
pub const CUPTI_DEVICE_ATTR_INSTRUCTION_THROUGHPUT_SINGLE_PRECISION: CUpti_DeviceAttribute = 5;
pub const CUPTI_DEVICE_ATTR_MAX_FRAME_BUFFERS: CUpti_DeviceAttribute = 6;
pub const CUPTI_DEVICE_ATTR_PCIE_LINK_RATE: CUpti_DeviceAttribute = 7;
pub const CUPTI_DEVICE_ATTR_PCIE_LINK_WIDTH: CUpti_DeviceAttribute = 8;
pub const CUPTI_DEVICE_ATTR_PCIE_GEN: CUpti_DeviceAttribute = 9;
pub const CUPTI_DEVICE_ATTR_DEVICE_CLASS: CUpti_DeviceAttribute = 10;
pub const CUPTI_DEVICE_ATTR_FLOP_SP_PER_CYCLE: CUpti_DeviceAttribute = 11;
pub const CUPTI_DEVICE_ATTR_FLOP_DP_PER_CYCLE: CUpti_DeviceAttribute = 12;
pub const CUPTI_DEVICE_ATTR_MAX_L2_UNITS: CUpti_DeviceAttribute = 13;
pub const CUPTI_DEVICE_ATTR_MAX_SHARED_MEMORY_CACHE_CONFIG_PREFER_SHARED: CUpti_DeviceAttribute =
    14;
pub const CUPTI_DEVICE_ATTR_MAX_SHARED_MEMORY_CACHE_CONFIG_PREFER_L1: CUpti_DeviceAttribute = 15;
pub const CUPTI_DEVICE_ATTR_MAX_SHARED_MEMORY_CACHE_CONFIG_PREFER_EQUAL: CUpti_DeviceAttribute = 16;
pub const CUPTI_DEVICE_ATTR_FLOP_HP_PER_CYCLE: CUpti_DeviceAttribute = 17;
pub const CUPTI_DEVICE_ATTR_NVLINK_PRESENT: CUpti_DeviceAttribute = 18;
pub const CUPTI_DEVICE_ATTR_GPU_CPU_NVLINK_BW: CUpti_DeviceAttribute = 19;
pub const CUPTI_DEVICE_ATTR_NVSWITCH_PRESENT: CUpti_DeviceAttribute = 20;
pub const CUPTI_DEVICE_ATTR_FORCE_INT: CUpti_DeviceAttribute = 2147483647;
pub type CUpti_DeviceAttribute = ::std::os::raw::c_int;
pub const CUPTI_EVENT_DOMAIN_ATTR_NAME: CUpti_EventDomainAttribute = 0;
pub const CUPTI_EVENT_DOMAIN_ATTR_INSTANCE_COUNT: CUpti_EventDomainAttribute = 1;
pub const CUPTI_EVENT_DOMAIN_ATTR_TOTAL_INSTANCE_COUNT: CUpti_EventDomainAttribute = 3;
pub const CUPTI_EVENT_DOMAIN_ATTR_COLLECTION_METHOD: CUpti_EventDomainAttribute = 4;
pub const CUPTI_EVENT_DOMAIN_ATTR_FORCE_INT: CUpti_EventDomainAttribute = 2147483647;
pub type CUpti_EventDomainAttribute = ::std::os::raw::c_int;
pub const CUPTI_EVENT_COLLECTION_METHOD_PM: CUpti_EventCollectionMethod = 0;
pub const CUPTI_EVENT_COLLECTION_METHOD_SM: CUpti_EventCollectionMethod = 1;
pub const CUPTI_EVENT_COLLECTION_METHOD_INSTRUMENTED: CUpti_EventCollectionMethod = 2;
pub const CUPTI_EVENT_COLLECTION_METHOD_NVLINK_TC: CUpti_EventCollectionMethod = 3;
pub const CUPTI_EVENT_COLLECTION_METHOD_FORCE_INT: CUpti_EventCollectionMethod = 2147483647;
pub type CUpti_EventCollectionMethod = ::std::os::raw::c_int;
pub const CUPTI_EVENT_GROUP_ATTR_EVENT_DOMAIN_ID: CUpti_EventGroupAttribute = 0;
pub const CUPTI_EVENT_GROUP_ATTR_PROFILE_ALL_DOMAIN_INSTANCES: CUpti_EventGroupAttribute = 1;
pub const CUPTI_EVENT_GROUP_ATTR_USER_DATA: CUpti_EventGroupAttribute = 2;
pub const CUPTI_EVENT_GROUP_ATTR_NUM_EVENTS: CUpti_EventGroupAttribute = 3;
pub const CUPTI_EVENT_GROUP_ATTR_EVENTS: CUpti_EventGroupAttribute = 4;
pub const CUPTI_EVENT_GROUP_ATTR_INSTANCE_COUNT: CUpti_EventGroupAttribute = 5;
pub const CUPTI_EVENT_GROUP_ATTR_PROFILING_SCOPE: CUpti_EventGroupAttribute = 6;
pub const CUPTI_EVENT_GROUP_ATTR_FORCE_INT: CUpti_EventGroupAttribute = 2147483647;
pub type CUpti_EventGroupAttribute = ::std::os::raw::c_int;
pub const CUPTI_EVENT_PROFILING_SCOPE_CONTEXT: CUpti_EventProfilingScope = 0;
pub const CUPTI_EVENT_PROFILING_SCOPE_DEVICE: CUpti_EventProfilingScope = 1;
pub const CUPTI_EVENT_PROFILING_SCOPE_BOTH: CUpti_EventProfilingScope = 2;
pub const CUPTI_EVENT_PROFILING_SCOPE_FORCE_INT: CUpti_EventProfilingScope = 2147483647;
pub type CUpti_EventProfilingScope = ::std::os::raw::c_int;
pub const CUPTI_EVENT_ATTR_NAME: CUpti_EventAttribute = 0;
pub const CUPTI_EVENT_ATTR_SHORT_DESCRIPTION: CUpti_EventAttribute = 1;
pub const CUPTI_EVENT_ATTR_LONG_DESCRIPTION: CUpti_EventAttribute = 2;
pub const CUPTI_EVENT_ATTR_CATEGORY: CUpti_EventAttribute = 3;
pub const CUPTI_EVENT_ATTR_PROFILING_SCOPE: CUpti_EventAttribute = 5;
pub const CUPTI_EVENT_ATTR_FORCE_INT: CUpti_EventAttribute = 2147483647;
pub type CUpti_EventAttribute = ::std::os::raw::c_int;
pub const CUPTI_EVENT_COLLECTION_MODE_CONTINUOUS: CUpti_EventCollectionMode = 0;
pub const CUPTI_EVENT_COLLECTION_MODE_KERNEL: CUpti_EventCollectionMode = 1;
pub const CUPTI_EVENT_COLLECTION_MODE_FORCE_INT: CUpti_EventCollectionMode = 2147483647;
pub type CUpti_EventCollectionMode = ::std::os::raw::c_int;
pub const CUPTI_EVENT_CATEGORY_INSTRUCTION: CUpti_EventCategory = 0;
pub const CUPTI_EVENT_CATEGORY_MEMORY: CUpti_EventCategory = 1;
pub const CUPTI_EVENT_CATEGORY_CACHE: CUpti_EventCategory = 2;
pub const CUPTI_EVENT_CATEGORY_PROFILE_TRIGGER: CUpti_EventCategory = 3;
pub const CUPTI_EVENT_CATEGORY_SYSTEM: CUpti_EventCategory = 4;
pub const CUPTI_EVENT_CATEGORY_FORCE_INT: CUpti_EventCategory = 2147483647;
pub type CUpti_EventCategory = ::std::os::raw::c_int;
pub const CUPTI_EVENT_READ_FLAG_NONE: CUpti_ReadEventFlags = 0;
pub const CUPTI_EVENT_READ_FLAG_FORCE_INT: CUpti_ReadEventFlags = 2147483647;
pub type CUpti_ReadEventFlags = ::std::os::raw::c_int;
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_EventGroupSet {
    pub numEventGroups: u32,
    pub eventGroups: *mut CUpti_EventGroup,
}
impl Default for CUpti_EventGroupSet {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_EventGroupSets {
    pub numSets: u32,
    pub sets: *mut CUpti_EventGroupSet,
}
impl Default for CUpti_EventGroupSets {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
pub type CUpti_KernelReplayUpdateFunc = ::std::option::Option<
    unsafe extern "C" fn(
        kernelName: *const ::std::os::raw::c_char,
        numReplaysDone: ::std::os::raw::c_int,
        customData: *mut ::std::os::raw::c_void,
    ),
>;
pub type CUpti_MetricID = u32;
pub const CUPTI_METRIC_CATEGORY_MEMORY: CUpti_MetricCategory = 0;
pub const CUPTI_METRIC_CATEGORY_INSTRUCTION: CUpti_MetricCategory = 1;
pub const CUPTI_METRIC_CATEGORY_MULTIPROCESSOR: CUpti_MetricCategory = 2;
pub const CUPTI_METRIC_CATEGORY_CACHE: CUpti_MetricCategory = 3;
pub const CUPTI_METRIC_CATEGORY_TEXTURE: CUpti_MetricCategory = 4;
pub const CUPTI_METRIC_CATEGORY_NVLINK: CUpti_MetricCategory = 5;
pub const CUPTI_METRIC_CATEGORY_PCIE: CUpti_MetricCategory = 6;
pub const CUPTI_METRIC_CATEGORY_FORCE_INT: CUpti_MetricCategory = 2147483647;
pub type CUpti_MetricCategory = ::std::os::raw::c_int;
pub const CUPTI_METRIC_EVALUATION_MODE_PER_INSTANCE: CUpti_MetricEvaluationMode = 1;
pub const CUPTI_METRIC_EVALUATION_MODE_AGGREGATE: CUpti_MetricEvaluationMode = 2;
pub const CUPTI_METRIC_EVALUATION_MODE_FORCE_INT: CUpti_MetricEvaluationMode = 2147483647;
pub type CUpti_MetricEvaluationMode = ::std::os::raw::c_int;
pub const CUPTI_METRIC_VALUE_KIND_DOUBLE: CUpti_MetricValueKind = 0;
pub const CUPTI_METRIC_VALUE_KIND_UINT64: CUpti_MetricValueKind = 1;
pub const CUPTI_METRIC_VALUE_KIND_PERCENT: CUpti_MetricValueKind = 2;
pub const CUPTI_METRIC_VALUE_KIND_THROUGHPUT: CUpti_MetricValueKind = 3;
pub const CUPTI_METRIC_VALUE_KIND_INT64: CUpti_MetricValueKind = 4;
pub const CUPTI_METRIC_VALUE_KIND_UTILIZATION_LEVEL: CUpti_MetricValueKind = 5;
pub const CUPTI_METRIC_VALUE_KIND_NVTX_EXTENDED_PAYLOAD: CUpti_MetricValueKind = 6;
pub const CUPTI_METRIC_VALUE_KIND_FORCE_INT: CUpti_MetricValueKind = 2147483647;
pub type CUpti_MetricValueKind = ::std::os::raw::c_int;
pub const CUPTI_METRIC_VALUE_UTILIZATION_IDLE: CUpti_MetricValueUtilizationLevel = 0;
pub const CUPTI_METRIC_VALUE_UTILIZATION_LOW: CUpti_MetricValueUtilizationLevel = 2;
pub const CUPTI_METRIC_VALUE_UTILIZATION_MID: CUpti_MetricValueUtilizationLevel = 5;
pub const CUPTI_METRIC_VALUE_UTILIZATION_HIGH: CUpti_MetricValueUtilizationLevel = 8;
pub const CUPTI_METRIC_VALUE_UTILIZATION_MAX: CUpti_MetricValueUtilizationLevel = 10;
pub const CUPTI_METRIC_VALUE_UTILIZATION_FORCE_INT: CUpti_MetricValueUtilizationLevel = 2147483647;
pub type CUpti_MetricValueUtilizationLevel = ::std::os::raw::c_int;
pub const CUPTI_METRIC_ATTR_NAME: CUpti_MetricAttribute = 0;
pub const CUPTI_METRIC_ATTR_SHORT_DESCRIPTION: CUpti_MetricAttribute = 1;
pub const CUPTI_METRIC_ATTR_LONG_DESCRIPTION: CUpti_MetricAttribute = 2;
pub const CUPTI_METRIC_ATTR_CATEGORY: CUpti_MetricAttribute = 3;
pub const CUPTI_METRIC_ATTR_VALUE_KIND: CUpti_MetricAttribute = 4;
pub const CUPTI_METRIC_ATTR_EVALUATION_MODE: CUpti_MetricAttribute = 5;
pub const CUPTI_METRIC_ATTR_FORCE_INT: CUpti_MetricAttribute = 2147483647;
pub type CUpti_MetricAttribute = ::std::os::raw::c_int;
#[repr(C)]
#[derive(Copy, Clone)]
pub union CUpti_MetricValue {
    pub metricValueDouble: f64,
    pub metricValueUint64: u64,
    pub metricValueInt64: i64,
    pub metricValuePercent: f64,
    pub metricValueThroughput: u64,
    pub metricValueUtilizationLevel: CUpti_MetricValueUtilizationLevel,
    pub metricValueNvtxExtendedPayload: u64,
}
impl Default for CUpti_MetricValue {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
pub const CUPTI_METRIC_PROPERTY_DEVICE_CLASS_TESLA: CUpti_MetricPropertyDeviceClass = 0;
pub const CUPTI_METRIC_PROPERTY_DEVICE_CLASS_QUADRO: CUpti_MetricPropertyDeviceClass = 1;
pub const CUPTI_METRIC_PROPERTY_DEVICE_CLASS_GEFORCE: CUpti_MetricPropertyDeviceClass = 2;
pub const CUPTI_METRIC_PROPERTY_DEVICE_CLASS_TEGRA: CUpti_MetricPropertyDeviceClass = 3;
pub type CUpti_MetricPropertyDeviceClass = ::std::os::raw::c_int;
pub const CUPTI_METRIC_PROPERTY_MULTIPROCESSOR_COUNT: CUpti_MetricPropertyID = 0;
pub const CUPTI_METRIC_PROPERTY_WARPS_PER_MULTIPROCESSOR: CUpti_MetricPropertyID = 1;
pub const CUPTI_METRIC_PROPERTY_KERNEL_GPU_TIME: CUpti_MetricPropertyID = 2;
pub const CUPTI_METRIC_PROPERTY_CLOCK_RATE: CUpti_MetricPropertyID = 3;
pub const CUPTI_METRIC_PROPERTY_FRAME_BUFFER_COUNT: CUpti_MetricPropertyID = 4;
pub const CUPTI_METRIC_PROPERTY_GLOBAL_MEMORY_BANDWIDTH: CUpti_MetricPropertyID = 5;
pub const CUPTI_METRIC_PROPERTY_PCIE_LINK_RATE: CUpti_MetricPropertyID = 6;
pub const CUPTI_METRIC_PROPERTY_PCIE_LINK_WIDTH: CUpti_MetricPropertyID = 7;
pub const CUPTI_METRIC_PROPERTY_PCIE_GEN: CUpti_MetricPropertyID = 8;
pub const CUPTI_METRIC_PROPERTY_DEVICE_CLASS: CUpti_MetricPropertyID = 9;
pub const CUPTI_METRIC_PROPERTY_FLOP_SP_PER_CYCLE: CUpti_MetricPropertyID = 10;
pub const CUPTI_METRIC_PROPERTY_FLOP_DP_PER_CYCLE: CUpti_MetricPropertyID = 11;
pub const CUPTI_METRIC_PROPERTY_L2_UNITS: CUpti_MetricPropertyID = 12;
pub const CUPTI_METRIC_PROPERTY_ECC_ENABLED: CUpti_MetricPropertyID = 13;
pub const CUPTI_METRIC_PROPERTY_FLOP_HP_PER_CYCLE: CUpti_MetricPropertyID = 14;
pub const CUPTI_METRIC_PROPERTY_GPU_CPU_NVLINK_BANDWIDTH: CUpti_MetricPropertyID = 15;
pub type CUpti_MetricPropertyID = ::std::os::raw::c_int;
pub const CUPTI_ACTIVITY_KIND_INVALID: CUpti_ActivityKind = 0;
pub const CUPTI_ACTIVITY_KIND_MEMCPY: CUpti_ActivityKind = 1;
pub const CUPTI_ACTIVITY_KIND_MEMSET: CUpti_ActivityKind = 2;
pub const CUPTI_ACTIVITY_KIND_KERNEL: CUpti_ActivityKind = 3;
pub const CUPTI_ACTIVITY_KIND_DRIVER: CUpti_ActivityKind = 4;
pub const CUPTI_ACTIVITY_KIND_RUNTIME: CUpti_ActivityKind = 5;
pub const CUPTI_ACTIVITY_KIND_EVENT: CUpti_ActivityKind = 6;
pub const CUPTI_ACTIVITY_KIND_METRIC: CUpti_ActivityKind = 7;
pub const CUPTI_ACTIVITY_KIND_DEVICE: CUpti_ActivityKind = 8;
pub const CUPTI_ACTIVITY_KIND_CONTEXT: CUpti_ActivityKind = 9;
pub const CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL: CUpti_ActivityKind = 10;
pub const CUPTI_ACTIVITY_KIND_NAME: CUpti_ActivityKind = 11;
pub const CUPTI_ACTIVITY_KIND_MARKER: CUpti_ActivityKind = 12;
pub const CUPTI_ACTIVITY_KIND_MARKER_DATA: CUpti_ActivityKind = 13;
pub const CUPTI_ACTIVITY_KIND_SOURCE_LOCATOR: CUpti_ActivityKind = 14;
pub const CUPTI_ACTIVITY_KIND_GLOBAL_ACCESS: CUpti_ActivityKind = 15;
pub const CUPTI_ACTIVITY_KIND_BRANCH: CUpti_ActivityKind = 16;
pub const CUPTI_ACTIVITY_KIND_OVERHEAD: CUpti_ActivityKind = 17;
pub const CUPTI_ACTIVITY_KIND_CDP_KERNEL: CUpti_ActivityKind = 18;
pub const CUPTI_ACTIVITY_KIND_PREEMPTION: CUpti_ActivityKind = 19;
pub const CUPTI_ACTIVITY_KIND_ENVIRONMENT: CUpti_ActivityKind = 20;
pub const CUPTI_ACTIVITY_KIND_EVENT_INSTANCE: CUpti_ActivityKind = 21;
pub const CUPTI_ACTIVITY_KIND_MEMCPY2: CUpti_ActivityKind = 22;
pub const CUPTI_ACTIVITY_KIND_METRIC_INSTANCE: CUpti_ActivityKind = 23;
pub const CUPTI_ACTIVITY_KIND_INSTRUCTION_EXECUTION: CUpti_ActivityKind = 24;
pub const CUPTI_ACTIVITY_KIND_UNIFIED_MEMORY_COUNTER: CUpti_ActivityKind = 25;
pub const CUPTI_ACTIVITY_KIND_FUNCTION: CUpti_ActivityKind = 26;
pub const CUPTI_ACTIVITY_KIND_MODULE: CUpti_ActivityKind = 27;
pub const CUPTI_ACTIVITY_KIND_DEVICE_ATTRIBUTE: CUpti_ActivityKind = 28;
pub const CUPTI_ACTIVITY_KIND_SHARED_ACCESS: CUpti_ActivityKind = 29;
pub const CUPTI_ACTIVITY_KIND_PC_SAMPLING: CUpti_ActivityKind = 30;
pub const CUPTI_ACTIVITY_KIND_PC_SAMPLING_RECORD_INFO: CUpti_ActivityKind = 31;
pub const CUPTI_ACTIVITY_KIND_INSTRUCTION_CORRELATION: CUpti_ActivityKind = 32;
pub const CUPTI_ACTIVITY_KIND_OPENACC_DATA: CUpti_ActivityKind = 33;
pub const CUPTI_ACTIVITY_KIND_OPENACC_LAUNCH: CUpti_ActivityKind = 34;
pub const CUPTI_ACTIVITY_KIND_OPENACC_OTHER: CUpti_ActivityKind = 35;
pub const CUPTI_ACTIVITY_KIND_CUDA_EVENT: CUpti_ActivityKind = 36;
pub const CUPTI_ACTIVITY_KIND_STREAM: CUpti_ActivityKind = 37;
pub const CUPTI_ACTIVITY_KIND_SYNCHRONIZATION: CUpti_ActivityKind = 38;
pub const CUPTI_ACTIVITY_KIND_EXTERNAL_CORRELATION: CUpti_ActivityKind = 39;
pub const CUPTI_ACTIVITY_KIND_NVLINK: CUpti_ActivityKind = 40;
pub const CUPTI_ACTIVITY_KIND_INSTANTANEOUS_EVENT: CUpti_ActivityKind = 41;
pub const CUPTI_ACTIVITY_KIND_INSTANTANEOUS_EVENT_INSTANCE: CUpti_ActivityKind = 42;
pub const CUPTI_ACTIVITY_KIND_INSTANTANEOUS_METRIC: CUpti_ActivityKind = 43;
pub const CUPTI_ACTIVITY_KIND_INSTANTANEOUS_METRIC_INSTANCE: CUpti_ActivityKind = 44;
pub const CUPTI_ACTIVITY_KIND_MEMORY: CUpti_ActivityKind = 45;
pub const CUPTI_ACTIVITY_KIND_PCIE: CUpti_ActivityKind = 46;
pub const CUPTI_ACTIVITY_KIND_OPENMP: CUpti_ActivityKind = 47;
pub const CUPTI_ACTIVITY_KIND_INTERNAL_LAUNCH_API: CUpti_ActivityKind = 48;
pub const CUPTI_ACTIVITY_KIND_MEMORY2: CUpti_ActivityKind = 49;
pub const CUPTI_ACTIVITY_KIND_MEMORY_POOL: CUpti_ActivityKind = 50;
pub const CUPTI_ACTIVITY_KIND_GRAPH_TRACE: CUpti_ActivityKind = 51;
pub const CUPTI_ACTIVITY_KIND_JIT: CUpti_ActivityKind = 52;
pub const CUPTI_ACTIVITY_KIND_DEVICE_GRAPH_TRACE: CUpti_ActivityKind = 53;
pub const CUPTI_ACTIVITY_KIND_MEM_DECOMPRESS: CUpti_ActivityKind = 54;
pub const CUPTI_ACTIVITY_KIND_CONFIDENTIAL_COMPUTE_ROTATION: CUpti_ActivityKind = 55;
pub const CUPTI_ACTIVITY_KIND_GRAPH_HOST_NODE: CUpti_ActivityKind = 56;
pub const CUPTI_ACTIVITY_KIND_COMPUTE_ENGINE_CTX_SWITCH: CUpti_ActivityKind = 57;
pub const CUPTI_ACTIVITY_KIND_HOST_LAUNCH: CUpti_ActivityKind = 58;
pub const CUPTI_ACTIVITY_KIND_GREEN_CONTEXT: CUpti_ActivityKind = 59;
pub const CUPTI_ACTIVITY_KIND_COUNT: CUpti_ActivityKind = 60;
pub const CUPTI_ACTIVITY_KIND_FORCE_INT: CUpti_ActivityKind = 2147483647;
pub type CUpti_ActivityKind = ::std::os::raw::c_int;
pub const CUPTI_ACTIVITY_OBJECT_UNKNOWN: CUpti_ActivityObjectKind = 0;
pub const CUPTI_ACTIVITY_OBJECT_PROCESS: CUpti_ActivityObjectKind = 1;
pub const CUPTI_ACTIVITY_OBJECT_THREAD: CUpti_ActivityObjectKind = 2;
pub const CUPTI_ACTIVITY_OBJECT_DEVICE: CUpti_ActivityObjectKind = 3;
pub const CUPTI_ACTIVITY_OBJECT_CONTEXT: CUpti_ActivityObjectKind = 4;
pub const CUPTI_ACTIVITY_OBJECT_STREAM: CUpti_ActivityObjectKind = 5;
pub const CUPTI_ACTIVITY_OBJECT_FORCE_INT: CUpti_ActivityObjectKind = 2147483647;
pub type CUpti_ActivityObjectKind = ::std::os::raw::c_int;
#[repr(C)]
#[derive(Copy, Clone)]
pub union CUpti_ActivityObjectKindId {
    pub pt: CUpti_ActivityObjectKindId__bindgen_ty_1,
    pub dcs: CUpti_ActivityObjectKindId__bindgen_ty_2,
}
#[repr(C)]
#[derive(Debug, Default, Copy, Clone)]
pub struct CUpti_ActivityObjectKindId__bindgen_ty_1 {
    pub processId: u32,
    pub threadId: u32,
}
#[repr(C)]
#[derive(Debug, Default, Copy, Clone)]
pub struct CUpti_ActivityObjectKindId__bindgen_ty_2 {
    pub deviceId: u32,
    pub contextId: u32,
    pub streamId: u32,
}
impl Default for CUpti_ActivityObjectKindId {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
#[repr(C)]
#[derive(Debug, Default, Copy, Clone)]
pub struct CUpti_ActivityOverheadCommandBufferFullData {
    pub commandBufferLength: u32,
    pub channelID: u32,
    pub channelType: u32,
}
pub const CUPTI_ACTIVITY_OVERHEAD_UNKNOWN: CUpti_ActivityOverheadKind = 0;
pub const CUPTI_ACTIVITY_OVERHEAD_DRIVER_COMPILER: CUpti_ActivityOverheadKind = 1;
pub const CUPTI_ACTIVITY_OVERHEAD_CUPTI_BUFFER_FLUSH: CUpti_ActivityOverheadKind = 65536;
pub const CUPTI_ACTIVITY_OVERHEAD_CUPTI_INSTRUMENTATION: CUpti_ActivityOverheadKind = 131072;
pub const CUPTI_ACTIVITY_OVERHEAD_CUPTI_RESOURCE: CUpti_ActivityOverheadKind = 196608;
pub const CUPTI_ACTIVITY_OVERHEAD_RUNTIME_TRIGGERED_MODULE_LOADING: CUpti_ActivityOverheadKind =
    262144;
pub const CUPTI_ACTIVITY_OVERHEAD_LAZY_FUNCTION_LOADING: CUpti_ActivityOverheadKind = 327680;
pub const CUPTI_ACTIVITY_OVERHEAD_COMMAND_BUFFER_FULL: CUpti_ActivityOverheadKind = 393216;
pub const CUPTI_ACTIVITY_OVERHEAD_ACTIVITY_BUFFER_REQUEST: CUpti_ActivityOverheadKind = 458752;
pub const CUPTI_ACTIVITY_OVERHEAD_UVM_ACTIVITY_INIT: CUpti_ActivityOverheadKind = 524288;
pub const CUPTI_ACTIVITY_OVERHEAD_FORCE_INT: CUpti_ActivityOverheadKind = 2147483647;
pub type CUpti_ActivityOverheadKind = ::std::os::raw::c_int;
pub const CUPTI_ACTIVITY_COMPUTE_API_UNKNOWN: CUpti_ActivityComputeApiKind = 0;
pub const CUPTI_ACTIVITY_COMPUTE_API_CUDA: CUpti_ActivityComputeApiKind = 1;
pub const CUPTI_ACTIVITY_COMPUTE_API_CUDA_MPS: CUpti_ActivityComputeApiKind = 2;
pub const CUPTI_ACTIVITY_COMPUTE_API_FORCE_INT: CUpti_ActivityComputeApiKind = 2147483647;
pub type CUpti_ActivityComputeApiKind = ::std::os::raw::c_int;
pub const CUPTI_ACTIVITY_FLAG_NONE: CUpti_ActivityFlag = 0;
pub const CUPTI_ACTIVITY_FLAG_DEVICE_CONCURRENT_KERNELS: CUpti_ActivityFlag = 1;
pub const CUPTI_ACTIVITY_FLAG_DEVICE_ATTRIBUTE_CUDEVICE: CUpti_ActivityFlag = 1;
pub const CUPTI_ACTIVITY_FLAG_MEMCPY_ASYNC: CUpti_ActivityFlag = 1;
pub const CUPTI_ACTIVITY_FLAG_MARKER_INSTANTANEOUS: CUpti_ActivityFlag = 1;
pub const CUPTI_ACTIVITY_FLAG_MARKER_START: CUpti_ActivityFlag = 2;
pub const CUPTI_ACTIVITY_FLAG_MARKER_END: CUpti_ActivityFlag = 4;
pub const CUPTI_ACTIVITY_FLAG_MARKER_SYNC_ACQUIRE: CUpti_ActivityFlag = 8;
pub const CUPTI_ACTIVITY_FLAG_MARKER_SYNC_ACQUIRE_SUCCESS: CUpti_ActivityFlag = 16;
pub const CUPTI_ACTIVITY_FLAG_MARKER_SYNC_ACQUIRE_FAILED: CUpti_ActivityFlag = 32;
pub const CUPTI_ACTIVITY_FLAG_MARKER_SYNC_RELEASE: CUpti_ActivityFlag = 64;
pub const CUPTI_ACTIVITY_FLAG_MARKER_COLOR_NONE: CUpti_ActivityFlag = 1;
pub const CUPTI_ACTIVITY_FLAG_MARKER_COLOR_ARGB: CUpti_ActivityFlag = 2;
pub const CUPTI_ACTIVITY_FLAG_GLOBAL_ACCESS_KIND_SIZE_MASK: CUpti_ActivityFlag = 255;
pub const CUPTI_ACTIVITY_FLAG_GLOBAL_ACCESS_KIND_LOAD: CUpti_ActivityFlag = 256;
pub const CUPTI_ACTIVITY_FLAG_GLOBAL_ACCESS_KIND_CACHED: CUpti_ActivityFlag = 512;
pub const CUPTI_ACTIVITY_FLAG_METRIC_OVERFLOWED: CUpti_ActivityFlag = 1;
pub const CUPTI_ACTIVITY_FLAG_METRIC_VALUE_INVALID: CUpti_ActivityFlag = 2;
pub const CUPTI_ACTIVITY_FLAG_INSTRUCTION_VALUE_INVALID: CUpti_ActivityFlag = 1;
pub const CUPTI_ACTIVITY_FLAG_INSTRUCTION_CLASS_MASK: CUpti_ActivityFlag = 510;
pub const CUPTI_ACTIVITY_FLAG_FLUSH_FORCED: CUpti_ActivityFlag = 1;
pub const CUPTI_ACTIVITY_FLAG_SHARED_ACCESS_KIND_SIZE_MASK: CUpti_ActivityFlag = 255;
pub const CUPTI_ACTIVITY_FLAG_SHARED_ACCESS_KIND_LOAD: CUpti_ActivityFlag = 256;
pub const CUPTI_ACTIVITY_FLAG_MEMSET_ASYNC: CUpti_ActivityFlag = 1;
pub const CUPTI_ACTIVITY_FLAG_THRASHING_IN_CPU: CUpti_ActivityFlag = 1;
pub const CUPTI_ACTIVITY_FLAG_THROTTLING_IN_CPU: CUpti_ActivityFlag = 1;
pub const CUPTI_ACTIVITY_FLAG_FORCE_INT: CUpti_ActivityFlag = 2147483647;
pub type CUpti_ActivityFlag = ::std::os::raw::c_int;
pub const CUPTI_ACTIVITY_PC_SAMPLING_STALL_INVALID: CUpti_ActivityPCSamplingStallReason = 0;
pub const CUPTI_ACTIVITY_PC_SAMPLING_STALL_NONE: CUpti_ActivityPCSamplingStallReason = 1;
pub const CUPTI_ACTIVITY_PC_SAMPLING_STALL_INST_FETCH: CUpti_ActivityPCSamplingStallReason = 2;
pub const CUPTI_ACTIVITY_PC_SAMPLING_STALL_EXEC_DEPENDENCY: CUpti_ActivityPCSamplingStallReason = 3;
pub const CUPTI_ACTIVITY_PC_SAMPLING_STALL_MEMORY_DEPENDENCY: CUpti_ActivityPCSamplingStallReason =
    4;
pub const CUPTI_ACTIVITY_PC_SAMPLING_STALL_TEXTURE: CUpti_ActivityPCSamplingStallReason = 5;
pub const CUPTI_ACTIVITY_PC_SAMPLING_STALL_SYNC: CUpti_ActivityPCSamplingStallReason = 6;
pub const CUPTI_ACTIVITY_PC_SAMPLING_STALL_CONSTANT_MEMORY_DEPENDENCY:
    CUpti_ActivityPCSamplingStallReason = 7;
pub const CUPTI_ACTIVITY_PC_SAMPLING_STALL_PIPE_BUSY: CUpti_ActivityPCSamplingStallReason = 8;
pub const CUPTI_ACTIVITY_PC_SAMPLING_STALL_MEMORY_THROTTLE: CUpti_ActivityPCSamplingStallReason = 9;
pub const CUPTI_ACTIVITY_PC_SAMPLING_STALL_NOT_SELECTED: CUpti_ActivityPCSamplingStallReason = 10;
pub const CUPTI_ACTIVITY_PC_SAMPLING_STALL_OTHER: CUpti_ActivityPCSamplingStallReason = 11;
pub const CUPTI_ACTIVITY_PC_SAMPLING_STALL_SLEEPING: CUpti_ActivityPCSamplingStallReason = 12;
pub const CUPTI_ACTIVITY_PC_SAMPLING_STALL_FORCE_INT: CUpti_ActivityPCSamplingStallReason =
    2147483647;
pub type CUpti_ActivityPCSamplingStallReason = ::std::os::raw::c_int;
pub const CUPTI_ACTIVITY_PC_SAMPLING_PERIOD_INVALID: CUpti_ActivityPCSamplingPeriod = 0;
pub const CUPTI_ACTIVITY_PC_SAMPLING_PERIOD_MIN: CUpti_ActivityPCSamplingPeriod = 1;
pub const CUPTI_ACTIVITY_PC_SAMPLING_PERIOD_LOW: CUpti_ActivityPCSamplingPeriod = 2;
pub const CUPTI_ACTIVITY_PC_SAMPLING_PERIOD_MID: CUpti_ActivityPCSamplingPeriod = 3;
pub const CUPTI_ACTIVITY_PC_SAMPLING_PERIOD_HIGH: CUpti_ActivityPCSamplingPeriod = 4;
pub const CUPTI_ACTIVITY_PC_SAMPLING_PERIOD_MAX: CUpti_ActivityPCSamplingPeriod = 5;
pub const CUPTI_ACTIVITY_PC_SAMPLING_PERIOD_FORCE_INT: CUpti_ActivityPCSamplingPeriod = 2147483647;
pub type CUpti_ActivityPCSamplingPeriod = ::std::os::raw::c_int;
pub const CUPTI_ACTIVITY_MEMCPY_KIND_UNKNOWN: CUpti_ActivityMemcpyKind = 0;
pub const CUPTI_ACTIVITY_MEMCPY_KIND_HTOD: CUpti_ActivityMemcpyKind = 1;
pub const CUPTI_ACTIVITY_MEMCPY_KIND_DTOH: CUpti_ActivityMemcpyKind = 2;
pub const CUPTI_ACTIVITY_MEMCPY_KIND_HTOA: CUpti_ActivityMemcpyKind = 3;
pub const CUPTI_ACTIVITY_MEMCPY_KIND_ATOH: CUpti_ActivityMemcpyKind = 4;
pub const CUPTI_ACTIVITY_MEMCPY_KIND_ATOA: CUpti_ActivityMemcpyKind = 5;
pub const CUPTI_ACTIVITY_MEMCPY_KIND_ATOD: CUpti_ActivityMemcpyKind = 6;
pub const CUPTI_ACTIVITY_MEMCPY_KIND_DTOA: CUpti_ActivityMemcpyKind = 7;
pub const CUPTI_ACTIVITY_MEMCPY_KIND_DTOD: CUpti_ActivityMemcpyKind = 8;
pub const CUPTI_ACTIVITY_MEMCPY_KIND_HTOH: CUpti_ActivityMemcpyKind = 9;
pub const CUPTI_ACTIVITY_MEMCPY_KIND_PTOP: CUpti_ActivityMemcpyKind = 10;
pub const CUPTI_ACTIVITY_MEMCPY_KIND_FORCE_INT: CUpti_ActivityMemcpyKind = 2147483647;
pub type CUpti_ActivityMemcpyKind = ::std::os::raw::c_int;
pub const CUPTI_ACTIVITY_MEMORY_KIND_UNKNOWN: CUpti_ActivityMemoryKind = 0;
pub const CUPTI_ACTIVITY_MEMORY_KIND_PAGEABLE: CUpti_ActivityMemoryKind = 1;
pub const CUPTI_ACTIVITY_MEMORY_KIND_PINNED: CUpti_ActivityMemoryKind = 2;
pub const CUPTI_ACTIVITY_MEMORY_KIND_DEVICE: CUpti_ActivityMemoryKind = 3;
pub const CUPTI_ACTIVITY_MEMORY_KIND_ARRAY: CUpti_ActivityMemoryKind = 4;
pub const CUPTI_ACTIVITY_MEMORY_KIND_MANAGED: CUpti_ActivityMemoryKind = 5;
pub const CUPTI_ACTIVITY_MEMORY_KIND_DEVICE_STATIC: CUpti_ActivityMemoryKind = 6;
pub const CUPTI_ACTIVITY_MEMORY_KIND_MANAGED_STATIC: CUpti_ActivityMemoryKind = 7;
pub const CUPTI_ACTIVITY_MEMORY_KIND_FORCE_INT: CUpti_ActivityMemoryKind = 2147483647;
pub type CUpti_ActivityMemoryKind = ::std::os::raw::c_int;
pub const CUPTI_ACTIVITY_PREEMPTION_KIND_UNKNOWN: CUpti_ActivityPreemptionKind = 0;
pub const CUPTI_ACTIVITY_PREEMPTION_KIND_SAVE: CUpti_ActivityPreemptionKind = 1;
pub const CUPTI_ACTIVITY_PREEMPTION_KIND_RESTORE: CUpti_ActivityPreemptionKind = 2;
pub const CUPTI_ACTIVITY_PREEMPTION_KIND_FORCE_INT: CUpti_ActivityPreemptionKind = 2147483647;
pub type CUpti_ActivityPreemptionKind = ::std::os::raw::c_int;
pub const CUPTI_ACTIVITY_ENVIRONMENT_UNKNOWN: CUpti_ActivityEnvironmentKind = 0;
pub const CUPTI_ACTIVITY_ENVIRONMENT_SPEED: CUpti_ActivityEnvironmentKind = 1;
pub const CUPTI_ACTIVITY_ENVIRONMENT_TEMPERATURE: CUpti_ActivityEnvironmentKind = 2;
pub const CUPTI_ACTIVITY_ENVIRONMENT_POWER: CUpti_ActivityEnvironmentKind = 3;
pub const CUPTI_ACTIVITY_ENVIRONMENT_COOLING: CUpti_ActivityEnvironmentKind = 4;
pub const CUPTI_ACTIVITY_ENVIRONMENT_COUNT: CUpti_ActivityEnvironmentKind = 5;
pub const CUPTI_ACTIVITY_ENVIRONMENT_KIND_FORCE_INT: CUpti_ActivityEnvironmentKind = 2147483647;
pub type CUpti_ActivityEnvironmentKind = ::std::os::raw::c_int;
pub const CUPTI_CLOCKS_THROTTLE_REASON_GPU_IDLE: CUpti_EnvironmentClocksThrottleReason = 1;
pub const CUPTI_CLOCKS_THROTTLE_REASON_USER_DEFINED_CLOCKS: CUpti_EnvironmentClocksThrottleReason =
    2;
pub const CUPTI_CLOCKS_THROTTLE_REASON_SW_POWER_CAP: CUpti_EnvironmentClocksThrottleReason = 4;
pub const CUPTI_CLOCKS_THROTTLE_REASON_HW_SLOWDOWN: CUpti_EnvironmentClocksThrottleReason = 8;
pub const CUPTI_CLOCKS_THROTTLE_REASON_UNKNOWN: CUpti_EnvironmentClocksThrottleReason = -2147483648;
pub const CUPTI_CLOCKS_THROTTLE_REASON_UNSUPPORTED: CUpti_EnvironmentClocksThrottleReason =
    1073741824;
pub const CUPTI_CLOCKS_THROTTLE_REASON_NONE: CUpti_EnvironmentClocksThrottleReason = 0;
pub const CUPTI_CLOCKS_THROTTLE_REASON_FORCE_INT: CUpti_EnvironmentClocksThrottleReason =
    2147483647;
pub type CUpti_EnvironmentClocksThrottleReason = ::std::os::raw::c_int;
pub const CUPTI_ACTIVITY_UNIFIED_MEMORY_COUNTER_SCOPE_UNKNOWN:
    CUpti_ActivityUnifiedMemoryCounterScope = 0;
pub const CUPTI_ACTIVITY_UNIFIED_MEMORY_COUNTER_SCOPE_PROCESS_SINGLE_DEVICE:
    CUpti_ActivityUnifiedMemoryCounterScope = 1;
pub const CUPTI_ACTIVITY_UNIFIED_MEMORY_COUNTER_SCOPE_PROCESS_ALL_DEVICES:
    CUpti_ActivityUnifiedMemoryCounterScope = 2;
pub const CUPTI_ACTIVITY_UNIFIED_MEMORY_COUNTER_SCOPE_COUNT:
    CUpti_ActivityUnifiedMemoryCounterScope = 3;
pub const CUPTI_ACTIVITY_UNIFIED_MEMORY_COUNTER_SCOPE_FORCE_INT:
    CUpti_ActivityUnifiedMemoryCounterScope = 2147483647;
pub type CUpti_ActivityUnifiedMemoryCounterScope = ::std::os::raw::c_int;
pub const CUPTI_ACTIVITY_UNIFIED_MEMORY_COUNTER_KIND_UNKNOWN:
    CUpti_ActivityUnifiedMemoryCounterKind = 0;
pub const CUPTI_ACTIVITY_UNIFIED_MEMORY_COUNTER_KIND_BYTES_TRANSFER_HTOD:
    CUpti_ActivityUnifiedMemoryCounterKind = 1;
pub const CUPTI_ACTIVITY_UNIFIED_MEMORY_COUNTER_KIND_BYTES_TRANSFER_DTOH:
    CUpti_ActivityUnifiedMemoryCounterKind = 2;
pub const CUPTI_ACTIVITY_UNIFIED_MEMORY_COUNTER_KIND_CPU_PAGE_FAULT_COUNT:
    CUpti_ActivityUnifiedMemoryCounterKind = 3;
pub const CUPTI_ACTIVITY_UNIFIED_MEMORY_COUNTER_KIND_GPU_PAGE_FAULT:
    CUpti_ActivityUnifiedMemoryCounterKind = 4;
pub const CUPTI_ACTIVITY_UNIFIED_MEMORY_COUNTER_KIND_THRASHING:
    CUpti_ActivityUnifiedMemoryCounterKind = 5;
pub const CUPTI_ACTIVITY_UNIFIED_MEMORY_COUNTER_KIND_THROTTLING:
    CUpti_ActivityUnifiedMemoryCounterKind = 6;
pub const CUPTI_ACTIVITY_UNIFIED_MEMORY_COUNTER_KIND_REMOTE_MAP:
    CUpti_ActivityUnifiedMemoryCounterKind = 7;
pub const CUPTI_ACTIVITY_UNIFIED_MEMORY_COUNTER_KIND_BYTES_TRANSFER_DTOD:
    CUpti_ActivityUnifiedMemoryCounterKind = 8;
pub const CUPTI_ACTIVITY_UNIFIED_MEMORY_COUNTER_KIND_COUNT: CUpti_ActivityUnifiedMemoryCounterKind =
    9;
pub const CUPTI_ACTIVITY_UNIFIED_MEMORY_COUNTER_KIND_FORCE_INT:
    CUpti_ActivityUnifiedMemoryCounterKind = 2147483647;
pub type CUpti_ActivityUnifiedMemoryCounterKind = ::std::os::raw::c_int;
pub const CUPTI_ACTIVITY_UNIFIED_MEMORY_ACCESS_TYPE_UNKNOWN: CUpti_ActivityUnifiedMemoryAccessType =
    0;
pub const CUPTI_ACTIVITY_UNIFIED_MEMORY_ACCESS_TYPE_READ: CUpti_ActivityUnifiedMemoryAccessType = 1;
pub const CUPTI_ACTIVITY_UNIFIED_MEMORY_ACCESS_TYPE_WRITE: CUpti_ActivityUnifiedMemoryAccessType =
    2;
pub const CUPTI_ACTIVITY_UNIFIED_MEMORY_ACCESS_TYPE_ATOMIC: CUpti_ActivityUnifiedMemoryAccessType =
    3;
pub const CUPTI_ACTIVITY_UNIFIED_MEMORY_ACCESS_TYPE_PREFETCH:
    CUpti_ActivityUnifiedMemoryAccessType = 4;
pub type CUpti_ActivityUnifiedMemoryAccessType = ::std::os::raw::c_int;
pub const CUPTI_ACTIVITY_UNIFIED_MEMORY_MIGRATION_CAUSE_UNKNOWN:
    CUpti_ActivityUnifiedMemoryMigrationCause = 0;
pub const CUPTI_ACTIVITY_UNIFIED_MEMORY_MIGRATION_CAUSE_USER:
    CUpti_ActivityUnifiedMemoryMigrationCause = 1;
pub const CUPTI_ACTIVITY_UNIFIED_MEMORY_MIGRATION_CAUSE_COHERENCE:
    CUpti_ActivityUnifiedMemoryMigrationCause = 2;
pub const CUPTI_ACTIVITY_UNIFIED_MEMORY_MIGRATION_CAUSE_PREFETCH:
    CUpti_ActivityUnifiedMemoryMigrationCause = 3;
pub const CUPTI_ACTIVITY_UNIFIED_MEMORY_MIGRATION_CAUSE_EVICTION:
    CUpti_ActivityUnifiedMemoryMigrationCause = 4;
pub const CUPTI_ACTIVITY_UNIFIED_MEMORY_MIGRATION_CAUSE_ACCESS_COUNTERS:
    CUpti_ActivityUnifiedMemoryMigrationCause = 5;
pub type CUpti_ActivityUnifiedMemoryMigrationCause = ::std::os::raw::c_int;
pub const CUPTI_ACTIVITY_UNIFIED_MEMORY_REMOTE_MAP_CAUSE_UNKNOWN:
    CUpti_ActivityUnifiedMemoryRemoteMapCause = 0;
pub const CUPTI_ACTIVITY_UNIFIED_MEMORY_REMOTE_MAP_CAUSE_COHERENCE:
    CUpti_ActivityUnifiedMemoryRemoteMapCause = 1;
pub const CUPTI_ACTIVITY_UNIFIED_MEMORY_REMOTE_MAP_CAUSE_THRASHING:
    CUpti_ActivityUnifiedMemoryRemoteMapCause = 2;
pub const CUPTI_ACTIVITY_UNIFIED_MEMORY_REMOTE_MAP_CAUSE_POLICY:
    CUpti_ActivityUnifiedMemoryRemoteMapCause = 3;
pub const CUPTI_ACTIVITY_UNIFIED_MEMORY_REMOTE_MAP_CAUSE_OUT_OF_MEMORY:
    CUpti_ActivityUnifiedMemoryRemoteMapCause = 4;
pub const CUPTI_ACTIVITY_UNIFIED_MEMORY_REMOTE_MAP_CAUSE_EVICTION:
    CUpti_ActivityUnifiedMemoryRemoteMapCause = 5;
pub type CUpti_ActivityUnifiedMemoryRemoteMapCause = ::std::os::raw::c_int;
pub const CUPTI_ACTIVITY_INSTRUCTION_CLASS_UNKNOWN: CUpti_ActivityInstructionClass = 0;
pub const CUPTI_ACTIVITY_INSTRUCTION_CLASS_FP_32: CUpti_ActivityInstructionClass = 1;
pub const CUPTI_ACTIVITY_INSTRUCTION_CLASS_FP_64: CUpti_ActivityInstructionClass = 2;
pub const CUPTI_ACTIVITY_INSTRUCTION_CLASS_INTEGER: CUpti_ActivityInstructionClass = 3;
pub const CUPTI_ACTIVITY_INSTRUCTION_CLASS_BIT_CONVERSION: CUpti_ActivityInstructionClass = 4;
pub const CUPTI_ACTIVITY_INSTRUCTION_CLASS_CONTROL_FLOW: CUpti_ActivityInstructionClass = 5;
pub const CUPTI_ACTIVITY_INSTRUCTION_CLASS_GLOBAL: CUpti_ActivityInstructionClass = 6;
pub const CUPTI_ACTIVITY_INSTRUCTION_CLASS_SHARED: CUpti_ActivityInstructionClass = 7;
pub const CUPTI_ACTIVITY_INSTRUCTION_CLASS_LOCAL: CUpti_ActivityInstructionClass = 8;
pub const CUPTI_ACTIVITY_INSTRUCTION_CLASS_GENERIC: CUpti_ActivityInstructionClass = 9;
pub const CUPTI_ACTIVITY_INSTRUCTION_CLASS_SURFACE: CUpti_ActivityInstructionClass = 10;
pub const CUPTI_ACTIVITY_INSTRUCTION_CLASS_CONSTANT: CUpti_ActivityInstructionClass = 11;
pub const CUPTI_ACTIVITY_INSTRUCTION_CLASS_TEXTURE: CUpti_ActivityInstructionClass = 12;
pub const CUPTI_ACTIVITY_INSTRUCTION_CLASS_GLOBAL_ATOMIC: CUpti_ActivityInstructionClass = 13;
pub const CUPTI_ACTIVITY_INSTRUCTION_CLASS_SHARED_ATOMIC: CUpti_ActivityInstructionClass = 14;
pub const CUPTI_ACTIVITY_INSTRUCTION_CLASS_SURFACE_ATOMIC: CUpti_ActivityInstructionClass = 15;
pub const CUPTI_ACTIVITY_INSTRUCTION_CLASS_INTER_THREAD_COMMUNICATION:
    CUpti_ActivityInstructionClass = 16;
pub const CUPTI_ACTIVITY_INSTRUCTION_CLASS_BARRIER: CUpti_ActivityInstructionClass = 17;
pub const CUPTI_ACTIVITY_INSTRUCTION_CLASS_MISCELLANEOUS: CUpti_ActivityInstructionClass = 18;
pub const CUPTI_ACTIVITY_INSTRUCTION_CLASS_FP_16: CUpti_ActivityInstructionClass = 19;
pub const CUPTI_ACTIVITY_INSTRUCTION_CLASS_UNIFORM: CUpti_ActivityInstructionClass = 20;
pub const CUPTI_ACTIVITY_INSTRUCTION_CLASS_KIND_FORCE_INT: CUpti_ActivityInstructionClass =
    2147483647;
pub type CUpti_ActivityInstructionClass = ::std::os::raw::c_int;
pub const CUPTI_ACTIVITY_PARTITIONED_GLOBAL_CACHE_CONFIG_UNKNOWN:
    CUpti_ActivityPartitionedGlobalCacheConfig = 0;
pub const CUPTI_ACTIVITY_PARTITIONED_GLOBAL_CACHE_CONFIG_NOT_SUPPORTED:
    CUpti_ActivityPartitionedGlobalCacheConfig = 1;
pub const CUPTI_ACTIVITY_PARTITIONED_GLOBAL_CACHE_CONFIG_OFF:
    CUpti_ActivityPartitionedGlobalCacheConfig = 2;
pub const CUPTI_ACTIVITY_PARTITIONED_GLOBAL_CACHE_CONFIG_ON:
    CUpti_ActivityPartitionedGlobalCacheConfig = 3;
pub const CUPTI_ACTIVITY_PARTITIONED_GLOBAL_CACHE_CONFIG_FORCE_INT:
    CUpti_ActivityPartitionedGlobalCacheConfig = 2147483647;
pub type CUpti_ActivityPartitionedGlobalCacheConfig = ::std::os::raw::c_int;
pub const CUPTI_ACTIVITY_SYNCHRONIZATION_TYPE_UNKNOWN: CUpti_ActivitySynchronizationType = 0;
pub const CUPTI_ACTIVITY_SYNCHRONIZATION_TYPE_EVENT_SYNCHRONIZE: CUpti_ActivitySynchronizationType =
    1;
pub const CUPTI_ACTIVITY_SYNCHRONIZATION_TYPE_STREAM_WAIT_EVENT: CUpti_ActivitySynchronizationType =
    2;
pub const CUPTI_ACTIVITY_SYNCHRONIZATION_TYPE_STREAM_SYNCHRONIZE:
    CUpti_ActivitySynchronizationType = 3;
pub const CUPTI_ACTIVITY_SYNCHRONIZATION_TYPE_CONTEXT_SYNCHRONIZE:
    CUpti_ActivitySynchronizationType = 4;
pub const CUPTI_ACTIVITY_SYNCHRONIZATION_TYPE_FORCE_INT: CUpti_ActivitySynchronizationType =
    2147483647;
pub type CUpti_ActivitySynchronizationType = ::std::os::raw::c_int;
pub const CUPTI_ACTIVITY_STREAM_CREATE_FLAG_UNKNOWN: CUpti_ActivityStreamFlag = 0;
pub const CUPTI_ACTIVITY_STREAM_CREATE_FLAG_DEFAULT: CUpti_ActivityStreamFlag = 1;
pub const CUPTI_ACTIVITY_STREAM_CREATE_FLAG_NON_BLOCKING: CUpti_ActivityStreamFlag = 2;
pub const CUPTI_ACTIVITY_STREAM_CREATE_FLAG_NULL: CUpti_ActivityStreamFlag = 3;
pub const CUPTI_ACTIVITY_STREAM_CREATE_MASK: CUpti_ActivityStreamFlag = 65535;
pub const CUPTI_ACTIVITY_STREAM_CREATE_FLAG_FORCE_INT: CUpti_ActivityStreamFlag = 2147483647;
pub type CUpti_ActivityStreamFlag = ::std::os::raw::c_int;
pub const CUPTI_LINK_FLAG_INVALID: CUpti_LinkFlag = 0;
pub const CUPTI_LINK_FLAG_PEER_ACCESS: CUpti_LinkFlag = 2;
pub const CUPTI_LINK_FLAG_SYSMEM_ACCESS: CUpti_LinkFlag = 4;
pub const CUPTI_LINK_FLAG_PEER_ATOMICS: CUpti_LinkFlag = 8;
pub const CUPTI_LINK_FLAG_SYSMEM_ATOMICS: CUpti_LinkFlag = 16;
pub const CUPTI_LINK_FLAG_FORCE_INT: CUpti_LinkFlag = 2147483647;
pub type CUpti_LinkFlag = ::std::os::raw::c_int;
pub const CUPTI_ACTIVITY_MEMORY_OPERATION_TYPE_INVALID: CUpti_ActivityMemoryOperationType = 0;
pub const CUPTI_ACTIVITY_MEMORY_OPERATION_TYPE_ALLOCATION: CUpti_ActivityMemoryOperationType = 1;
pub const CUPTI_ACTIVITY_MEMORY_OPERATION_TYPE_RELEASE: CUpti_ActivityMemoryOperationType = 2;
pub const CUPTI_ACTIVITY_MEMORY_OPERATION_TYPE_FORCE_INT: CUpti_ActivityMemoryOperationType =
    2147483647;
pub type CUpti_ActivityMemoryOperationType = ::std::os::raw::c_int;
pub const CUPTI_ACTIVITY_MEMORY_POOL_TYPE_INVALID: CUpti_ActivityMemoryPoolType = 0;
pub const CUPTI_ACTIVITY_MEMORY_POOL_TYPE_LOCAL: CUpti_ActivityMemoryPoolType = 1;
pub const CUPTI_ACTIVITY_MEMORY_POOL_TYPE_IMPORTED: CUpti_ActivityMemoryPoolType = 2;
pub const CUPTI_ACTIVITY_MEMORY_POOL_TYPE_FORCE_INT: CUpti_ActivityMemoryPoolType = 2147483647;
pub type CUpti_ActivityMemoryPoolType = ::std::os::raw::c_int;
pub const CUPTI_ACTIVITY_MEMORY_POOL_OPERATION_TYPE_INVALID: CUpti_ActivityMemoryPoolOperationType =
    0;
pub const CUPTI_ACTIVITY_MEMORY_POOL_OPERATION_TYPE_CREATED: CUpti_ActivityMemoryPoolOperationType =
    1;
pub const CUPTI_ACTIVITY_MEMORY_POOL_OPERATION_TYPE_DESTROYED:
    CUpti_ActivityMemoryPoolOperationType = 2;
pub const CUPTI_ACTIVITY_MEMORY_POOL_OPERATION_TYPE_TRIMMED: CUpti_ActivityMemoryPoolOperationType =
    3;
pub const CUPTI_ACTIVITY_MEMORY_POOL_OPERATION_TYPE_FORCE_INT:
    CUpti_ActivityMemoryPoolOperationType = 2147483647;
pub type CUpti_ActivityMemoryPoolOperationType = ::std::os::raw::c_int;
pub const CUPTI_CHANNEL_TYPE_INVALID: CUpti_ChannelType = 0;
pub const CUPTI_CHANNEL_TYPE_COMPUTE: CUpti_ChannelType = 1;
pub const CUPTI_CHANNEL_TYPE_ASYNC_MEMCPY: CUpti_ChannelType = 2;
pub const CUPTI_CHANNEL_TYPE_DECOMP: CUpti_ChannelType = 3;
pub const CUPTI_CHANNEL_TYPE_FORCE_INT: CUpti_ChannelType = 2147483647;
pub type CUpti_ChannelType = ::std::os::raw::c_int;
pub const CUPTI_CONTEXT_CIG_MODE_NONE: CUpti_ContextCigMode = 0;
pub const CUPTI_CONTEXT_CIG_MODE_CIG: CUpti_ContextCigMode = 1;
pub const CUPTI_CONTEXT_CIG_MODE_CIG_FALLBACK: CUpti_ContextCigMode = 2;
pub const CUPTI_CONTEXT_CIG_MODE_FORCE_INT: CUpti_ContextCigMode = 2147483647;
pub type CUpti_ContextCigMode = ::std::os::raw::c_int;
pub const CUPTI_NVTX_EXT_PAYLOAD_TYPE_UNKNOWN: CUpti_NvtxExtPayloadType = 0;
pub const CUPTI_NVTX_EXT_PAYLOAD_TYPE_SCHEMA: CUpti_NvtxExtPayloadType = 1;
pub const CUPTI_NVTX_EXT_PAYLOAD_TYPE_ENUM: CUpti_NvtxExtPayloadType = 2;
pub const CUPTI_NVTX_EXT_PAYLOAD_TYPE_FORCE_INT: CUpti_NvtxExtPayloadType = 2147483647;
pub type CUpti_NvtxExtPayloadType = ::std::os::raw::c_int;
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_NvtxExtPayloadAttr {
    pub structSize: u32,
    pub type_: u32,
    pub attributes: *mut ::std::os::raw::c_void,
}
impl Default for CUpti_NvtxExtPayloadAttr {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
#[repr(C)]
#[repr(align(8))]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_ActivityUnifiedMemoryCounterConfig {
    pub scope: CUpti_ActivityUnifiedMemoryCounterScope,
    pub kind: CUpti_ActivityUnifiedMemoryCounterKind,
    pub deviceId: u32,
    pub enable: u32,
}
impl Default for CUpti_ActivityUnifiedMemoryCounterConfig {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
#[repr(C)]
#[repr(align(8))]
#[derive(Debug, Default, Copy, Clone)]
pub struct CUpti_ActivityAutoBoostState {
    pub enabled: u32,
    pub pid: u32,
}
#[repr(C)]
#[repr(align(8))]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_ActivityPCSamplingConfig {
    pub size: u32,
    pub samplingPeriod: CUpti_ActivityPCSamplingPeriod,
    pub samplingPeriod2: u32,
}
impl Default for CUpti_ActivityPCSamplingConfig {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
#[repr(C, packed)]
#[derive(Debug, Default, Copy, Clone)]
pub struct CUpti_ActivityFieldLayoutEntry {
    pub structSize: usize,
    pub fieldId: ::std::os::raw::c_int,
    pub offset: usize,
    pub size: usize,
    pub alignment: usize,
}
#[repr(C, packed)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_ActivityRecordLayout {
    pub structSize: usize,
    pub pEntries: *mut CUpti_ActivityFieldLayoutEntry,
    pub numFields: usize,
    pub recordSize: usize,
}
impl Default for CUpti_ActivityRecordLayout {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
#[repr(C, packed)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_ActivityFieldSelection {
    pub structSize: usize,
    pub numFields: usize,
    pub pFieldIds: *mut ::std::os::raw::c_int,
}
impl Default for CUpti_ActivityFieldSelection {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
#[repr(C)]
#[repr(align(8))]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_Activity {
    pub kind: CUpti_ActivityKind,
}
impl Default for CUpti_Activity {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_ActivityMemcpy7 {
    pub kind: CUpti_ActivityKind,
    pub copyKind: u8,
    pub srcKind: u8,
    pub dstKind: u8,
    pub flags: u8,
    pub bytes: u64,
    pub start: u64,
    pub end: u64,
    pub deviceId: u32,
    pub contextId: u32,
    pub streamId: u32,
    pub correlationId: u32,
    pub runtimeCorrelationId: u32,
    pub pad: u32,
    pub reserved0: *mut ::std::os::raw::c_void,
    pub graphNodeId: u64,
    pub graphId: u32,
    pub channelID: u32,
    pub channelType: CUpti_ChannelType,
    pub isDeviceLaunched: u8,
    pub pad2: [u8; 3usize],
    pub copyCount: u64,
    pub sourceGraphId: u32,
    pub pad3: u32,
    pub sourceGraphNodeId: u64,
}
impl Default for CUpti_ActivityMemcpy7 {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
pub const MEMCPY_FIELD_KIND: CUpti_ActivityMemcpyFieldIds = 0;
pub const MEMCPY_FIELD_COPY_KIND: CUpti_ActivityMemcpyFieldIds = 1;
pub const MEMCPY_FIELD_SRC_KIND: CUpti_ActivityMemcpyFieldIds = 2;
pub const MEMCPY_FIELD_DST_KIND: CUpti_ActivityMemcpyFieldIds = 3;
pub const MEMCPY_FIELD_FLAGS: CUpti_ActivityMemcpyFieldIds = 4;
pub const MEMCPY_FIELD_BYTES: CUpti_ActivityMemcpyFieldIds = 5;
pub const MEMCPY_FIELD_START: CUpti_ActivityMemcpyFieldIds = 6;
pub const MEMCPY_FIELD_END: CUpti_ActivityMemcpyFieldIds = 7;
pub const MEMCPY_FIELD_DEVICE_ID: CUpti_ActivityMemcpyFieldIds = 8;
pub const MEMCPY_FIELD_CONTEXT_ID: CUpti_ActivityMemcpyFieldIds = 9;
pub const MEMCPY_FIELD_STREAM_ID: CUpti_ActivityMemcpyFieldIds = 10;
pub const MEMCPY_FIELD_CORRELATION_ID: CUpti_ActivityMemcpyFieldIds = 11;
pub const MEMCPY_FIELD_GRAPH_NODE_ID: CUpti_ActivityMemcpyFieldIds = 12;
pub const MEMCPY_FIELD_GRAPH_ID: CUpti_ActivityMemcpyFieldIds = 13;
pub const MEMCPY_FIELD_CHANNEL_ID: CUpti_ActivityMemcpyFieldIds = 14;
pub const MEMCPY_FIELD_CHANNEL_TYPE: CUpti_ActivityMemcpyFieldIds = 15;
pub const MEMCPY_FIELD_IS_DEVICE_LAUNCHED: CUpti_ActivityMemcpyFieldIds = 16;
pub const MEMCPY_FIELD_COPY_COUNT: CUpti_ActivityMemcpyFieldIds = 17;
pub const MEMCPY_FIELD_SOURCE_GRAPH_ID: CUpti_ActivityMemcpyFieldIds = 18;
pub const MEMCPY_FIELD_SOURCE_GRAPH_NODE_ID: CUpti_ActivityMemcpyFieldIds = 19;
pub const MEMCPY_FIELD_MAX: CUpti_ActivityMemcpyFieldIds = 20;
pub type CUpti_ActivityMemcpyFieldIds = ::std::os::raw::c_int;
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_ActivityMemcpyPtoP4 {
    pub kind: CUpti_ActivityKind,
    pub copyKind: u8,
    pub srcKind: u8,
    pub dstKind: u8,
    pub flags: u8,
    pub bytes: u64,
    pub start: u64,
    pub end: u64,
    pub deviceId: u32,
    pub contextId: u32,
    pub streamId: u32,
    pub srcDeviceId: u32,
    pub srcContextId: u32,
    pub dstDeviceId: u32,
    pub dstContextId: u32,
    pub correlationId: u32,
    pub reserved0: *mut ::std::os::raw::c_void,
    pub graphNodeId: u64,
    pub graphId: u32,
    pub channelID: u32,
    pub channelType: CUpti_ChannelType,
}
impl Default for CUpti_ActivityMemcpyPtoP4 {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
pub const MEMCPY2_FIELD_KIND: CUpti_ActivityMemcpy2FieldIds = 0;
pub const MEMCPY2_FIELD_COPY_KIND: CUpti_ActivityMemcpy2FieldIds = 1;
pub const MEMCPY2_FIELD_SRC_KIND: CUpti_ActivityMemcpy2FieldIds = 2;
pub const MEMCPY2_FIELD_DST_KIND: CUpti_ActivityMemcpy2FieldIds = 3;
pub const MEMCPY2_FIELD_FLAGS: CUpti_ActivityMemcpy2FieldIds = 4;
pub const MEMCPY2_FIELD_BYTES: CUpti_ActivityMemcpy2FieldIds = 5;
pub const MEMCPY2_FIELD_START: CUpti_ActivityMemcpy2FieldIds = 6;
pub const MEMCPY2_FIELD_END: CUpti_ActivityMemcpy2FieldIds = 7;
pub const MEMCPY2_FIELD_DEVICE_ID: CUpti_ActivityMemcpy2FieldIds = 8;
pub const MEMCPY2_FIELD_CONTEXT_ID: CUpti_ActivityMemcpy2FieldIds = 9;
pub const MEMCPY2_FIELD_STREAM_ID: CUpti_ActivityMemcpy2FieldIds = 10;
pub const MEMCPY2_FIELD_SRC_DEVICE_ID: CUpti_ActivityMemcpy2FieldIds = 11;
pub const MEMCPY2_FIELD_SRC_CONTEXT_ID: CUpti_ActivityMemcpy2FieldIds = 12;
pub const MEMCPY2_FIELD_DST_DEVICE_ID: CUpti_ActivityMemcpy2FieldIds = 13;
pub const MEMCPY2_FIELD_DST_CONTEXT_ID: CUpti_ActivityMemcpy2FieldIds = 14;
pub const MEMCPY2_FIELD_CORRELATION_ID: CUpti_ActivityMemcpy2FieldIds = 15;
pub const MEMCPY2_FIELD_GRAPH_NODE_ID: CUpti_ActivityMemcpy2FieldIds = 16;
pub const MEMCPY2_FIELD_GRAPH_ID: CUpti_ActivityMemcpy2FieldIds = 17;
pub const MEMCPY2_FIELD_CHANNEL_ID: CUpti_ActivityMemcpy2FieldIds = 18;
pub const MEMCPY2_FIELD_CHANNEL_TYPE: CUpti_ActivityMemcpy2FieldIds = 19;
pub const MEMCPY2_FIELD_MAX: CUpti_ActivityMemcpy2FieldIds = 20;
pub type CUpti_ActivityMemcpy2FieldIds = ::std::os::raw::c_int;
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_ActivityMemset5 {
    pub kind: CUpti_ActivityKind,
    pub value: u32,
    pub bytes: u64,
    pub start: u64,
    pub end: u64,
    pub deviceId: u32,
    pub contextId: u32,
    pub streamId: u32,
    pub correlationId: u32,
    pub flags: u16,
    pub memoryKind: u16,
    pub pad: u32,
    pub reserved0: *mut ::std::os::raw::c_void,
    pub graphNodeId: u64,
    pub graphId: u32,
    pub channelID: u32,
    pub channelType: CUpti_ChannelType,
    pub isDeviceLaunched: u8,
    pub pad2: [u8; 3usize],
    pub sourceGraphId: u32,
    pub pad3: u32,
    pub sourceGraphNodeId: u64,
}
impl Default for CUpti_ActivityMemset5 {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
pub const MEMSET_FIELD_KIND: CUpti_ActivityMemsetFieldIds = 0;
pub const MEMSET_FIELD_VALUE: CUpti_ActivityMemsetFieldIds = 1;
pub const MEMSET_FIELD_BYTES: CUpti_ActivityMemsetFieldIds = 2;
pub const MEMSET_FIELD_START: CUpti_ActivityMemsetFieldIds = 3;
pub const MEMSET_FIELD_END: CUpti_ActivityMemsetFieldIds = 4;
pub const MEMSET_FIELD_DEVICE_ID: CUpti_ActivityMemsetFieldIds = 5;
pub const MEMSET_FIELD_CONTEXT_ID: CUpti_ActivityMemsetFieldIds = 6;
pub const MEMSET_FIELD_STREAM_ID: CUpti_ActivityMemsetFieldIds = 7;
pub const MEMSET_FIELD_CORRELATION_ID: CUpti_ActivityMemsetFieldIds = 8;
pub const MEMSET_FIELD_FLAGS: CUpti_ActivityMemsetFieldIds = 9;
pub const MEMSET_FIELD_MEMORY_KIND: CUpti_ActivityMemsetFieldIds = 10;
pub const MEMSET_FIELD_GRAPH_NODE_ID: CUpti_ActivityMemsetFieldIds = 11;
pub const MEMSET_FIELD_GRAPH_ID: CUpti_ActivityMemsetFieldIds = 12;
pub const MEMSET_FIELD_CHANNEL_ID: CUpti_ActivityMemsetFieldIds = 13;
pub const MEMSET_FIELD_CHANNEL_TYPE: CUpti_ActivityMemsetFieldIds = 14;
pub const MEMSET_FIELD_IS_DEVICE_LAUNCHED: CUpti_ActivityMemsetFieldIds = 15;
pub const MEMSET_FIELD_SOURCE_GRAPH_ID: CUpti_ActivityMemsetFieldIds = 16;
pub const MEMSET_FIELD_SOURCE_GRAPH_NODE_ID: CUpti_ActivityMemsetFieldIds = 17;
pub const MEMSET_FIELD_MAX: CUpti_ActivityMemsetFieldIds = 18;
pub type CUpti_ActivityMemsetFieldIds = ::std::os::raw::c_int;
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_ActivityMemory {
    pub kind: CUpti_ActivityKind,
    pub memoryKind: CUpti_ActivityMemoryKind,
    pub address: u64,
    pub bytes: u64,
    pub start: u64,
    pub end: u64,
    pub allocPC: u64,
    pub freePC: u64,
    pub processId: u32,
    pub deviceId: u32,
    pub contextId: u32,
    pub pad: u32,
    pub name: *const ::std::os::raw::c_char,
}
impl Default for CUpti_ActivityMemory {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
#[repr(C)]
#[derive(Copy, Clone)]
pub struct CUpti_ActivityMemory4 {
    pub kind: CUpti_ActivityKind,
    pub memoryOperationType: CUpti_ActivityMemoryOperationType,
    pub memoryKind: CUpti_ActivityMemoryKind,
    pub correlationId: u32,
    pub address: u64,
    pub bytes: u64,
    pub timestamp: u64,
    pub PC: u64,
    pub processId: u32,
    pub deviceId: u32,
    pub contextId: u32,
    pub streamId: u32,
    pub name: *const ::std::os::raw::c_char,
    pub isAsync: u32,
    pub pad1: u32,
    pub memoryPoolConfig: CUpti_ActivityMemory4__bindgen_ty_1,
    pub source: *const ::std::os::raw::c_char,
}
#[repr(C)]
#[derive(Copy, Clone)]
pub struct CUpti_ActivityMemory4__bindgen_ty_1 {
    pub memoryPoolType: CUpti_ActivityMemoryPoolType,
    pub pad2: u32,
    pub address: u64,
    pub releaseThreshold: u64,
    pub pool: CUpti_ActivityMemory4__bindgen_ty_1__bindgen_ty_1,
    pub utilizedSize: u64,
}
#[repr(C, packed)]
#[derive(Copy, Clone)]
pub union CUpti_ActivityMemory4__bindgen_ty_1__bindgen_ty_1 {
    pub size: u64,
    pub processId: u64,
}
impl Default for CUpti_ActivityMemory4__bindgen_ty_1__bindgen_ty_1 {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
impl Default for CUpti_ActivityMemory4__bindgen_ty_1 {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
impl Default for CUpti_ActivityMemory4 {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
pub const MEMORY_FIELD_KIND: CUpti_ActivityMemoryFieldIds = 0;
pub const MEMORY_FIELD_OPERATION_TYPE: CUpti_ActivityMemoryFieldIds = 1;
pub const MEMORY_FIELD_MEMORY_KIND: CUpti_ActivityMemoryFieldIds = 2;
pub const MEMORY_FIELD_CORRELATION_ID: CUpti_ActivityMemoryFieldIds = 3;
pub const MEMORY_FIELD_ADDRESS: CUpti_ActivityMemoryFieldIds = 4;
pub const MEMORY_FIELD_BYTES: CUpti_ActivityMemoryFieldIds = 5;
pub const MEMORY_FIELD_TIMESTAMP: CUpti_ActivityMemoryFieldIds = 6;
pub const MEMORY_FIELD_PROCESS_ID: CUpti_ActivityMemoryFieldIds = 7;
pub const MEMORY_FIELD_DEVICE_ID: CUpti_ActivityMemoryFieldIds = 8;
pub const MEMORY_FIELD_CONTEXT_ID: CUpti_ActivityMemoryFieldIds = 9;
pub const MEMORY_FIELD_STREAM_ID: CUpti_ActivityMemoryFieldIds = 10;
pub const MEMORY_FIELD_IS_ASYNC: CUpti_ActivityMemoryFieldIds = 11;
pub const MEMORY_FIELD_POOL_TYPE: CUpti_ActivityMemoryFieldIds = 12;
pub const MEMORY_FIELD_POOL_ADDRESS: CUpti_ActivityMemoryFieldIds = 13;
pub const MEMORY_FIELD_POOL_RELEASE_THRESHOLD: CUpti_ActivityMemoryFieldIds = 14;
pub const MEMORY_FIELD_POOL_SIZE: CUpti_ActivityMemoryFieldIds = 15;
pub const MEMORY_FIELD_POOL_PROCESS_ID: CUpti_ActivityMemoryFieldIds = 16;
pub const MEMORY_FIELD_POOL_UTILIZED_SIZE: CUpti_ActivityMemoryFieldIds = 17;
pub const MEMORY_FIELD_SOURCE: CUpti_ActivityMemoryFieldIds = 18;
pub const MEMORY_FIELD_MAX: CUpti_ActivityMemoryFieldIds = 19;
pub type CUpti_ActivityMemoryFieldIds = ::std::os::raw::c_int;
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_ActivityMemoryPool3 {
    pub kind: CUpti_ActivityKind,
    pub memoryPoolOperationType: CUpti_ActivityMemoryPoolOperationType,
    pub memoryPoolType: CUpti_ActivityMemoryPoolType,
    pub correlationId: u32,
    pub processId: u32,
    pub deviceId: u32,
    pub minBytesToKeep: usize,
    pub address: u64,
    pub size: u64,
    pub releaseThreshold: u64,
    pub timestamp: u64,
    pub utilizedSize: u64,
    pub isManagedPool: u8,
    pub pad2: [u8; 7usize],
}
impl Default for CUpti_ActivityMemoryPool3 {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
pub const MEMORY_POOL_FIELD_KIND: CUpti_ActivityMemoryPoolFieldIds = 0;
pub const MEMORY_POOL_FIELD_OPERATION_TYPE: CUpti_ActivityMemoryPoolFieldIds = 1;
pub const MEMORY_POOL_FIELD_POOL_TYPE: CUpti_ActivityMemoryPoolFieldIds = 2;
pub const MEMORY_POOL_FIELD_CORRELATION_ID: CUpti_ActivityMemoryPoolFieldIds = 3;
pub const MEMORY_POOL_FIELD_PROCESS_ID: CUpti_ActivityMemoryPoolFieldIds = 4;
pub const MEMORY_POOL_FIELD_DEVICE_ID: CUpti_ActivityMemoryPoolFieldIds = 5;
pub const MEMORY_POOL_FIELD_MIN_BYTES_TO_KEEP: CUpti_ActivityMemoryPoolFieldIds = 6;
pub const MEMORY_POOL_FIELD_ADDRESS: CUpti_ActivityMemoryPoolFieldIds = 7;
pub const MEMORY_POOL_FIELD_SIZE: CUpti_ActivityMemoryPoolFieldIds = 8;
pub const MEMORY_POOL_FIELD_RELEASE_THRESHOLD: CUpti_ActivityMemoryPoolFieldIds = 9;
pub const MEMORY_POOL_FIELD_TIMESTAMP: CUpti_ActivityMemoryPoolFieldIds = 10;
pub const MEMORY_POOL_FIELD_UTILIZED_SIZE: CUpti_ActivityMemoryPoolFieldIds = 11;
pub const MEMORY_POOL_FIELD_IS_MANAGED_POOL: CUpti_ActivityMemoryPoolFieldIds = 12;
pub const MEMORY_POOL_FIELD_MAX: CUpti_ActivityMemoryPoolFieldIds = 13;
pub type CUpti_ActivityMemoryPoolFieldIds = ::std::os::raw::c_int;
pub const CUPTI_ACTIVITY_LAUNCH_TYPE_REGULAR: CUpti_ActivityLaunchType = 0;
pub const CUPTI_ACTIVITY_LAUNCH_TYPE_COOPERATIVE_SINGLE_DEVICE: CUpti_ActivityLaunchType = 1;
pub const CUPTI_ACTIVITY_LAUNCH_TYPE_COOPERATIVE_MULTI_DEVICE: CUpti_ActivityLaunchType = 2;
pub const CUPTI_ACTIVITY_LAUNCH_TYPE_CBL_COMMANDLIST: CUpti_ActivityLaunchType = 3;
pub type CUpti_ActivityLaunchType = ::std::os::raw::c_int;
pub const CUPTI_FUNC_SHMEM_LIMIT_DEFAULT: CUpti_FuncShmemLimitConfig = 0;
pub const CUPTI_FUNC_SHMEM_LIMIT_OPTIN: CUpti_FuncShmemLimitConfig = 1;
pub const CUPTI_FUNC_SHMEM_LIMIT_FORCE_INT: CUpti_FuncShmemLimitConfig = 2147483647;
pub type CUpti_FuncShmemLimitConfig = ::std::os::raw::c_int;
pub const CUPTI_FUNC_EXECUTION_MODEL_UNKNOWN: CUpti_FuncExecutionModel = 0;
pub const CUPTI_FUNC_EXECUTION_MODEL_SIMT: CUpti_FuncExecutionModel = 1;
pub const CUPTI_FUNC_EXECUTION_MODEL_TILE: CUpti_FuncExecutionModel = 2;
pub const CUPTI_FUNC_EXECUTION_MODEL_HYBRID: CUpti_FuncExecutionModel = 3;
pub const CUPTI_FUNC_EXECUTION_MODEL_SIZE: CUpti_FuncExecutionModel = 4;
pub const CUPTI_FUNC_EXECUTION_MODEL_FORCE_INT: CUpti_FuncExecutionModel = 2147483647;
pub type CUpti_FuncExecutionModel = ::std::os::raw::c_int;
#[repr(C)]
#[derive(Copy, Clone)]
pub struct CUpti_ActivityKernel13 {
    pub kind: CUpti_ActivityKind,
    pub cacheConfig: CUpti_ActivityKernel13__bindgen_ty_1,
    pub sharedMemoryConfig: u8,
    pub registersPerThread: u16,
    pub partitionedGlobalCacheRequested: CUpti_ActivityPartitionedGlobalCacheConfig,
    pub partitionedGlobalCacheExecuted: CUpti_ActivityPartitionedGlobalCacheConfig,
    pub start: u64,
    pub end: u64,
    pub completed: u64,
    pub deviceId: u32,
    pub contextId: u32,
    pub streamId: u32,
    pub gridX: i32,
    pub gridY: i32,
    pub gridZ: i32,
    pub blockX: i32,
    pub blockY: i32,
    pub blockZ: i32,
    pub staticSharedMemory: i32,
    pub dynamicSharedMemory: i32,
    pub localMemoryPerThread: u32,
    pub localMemoryTotal: u32,
    pub correlationId: u32,
    pub gridId: i64,
    pub name: *const ::std::os::raw::c_char,
    pub reserved0: *mut ::std::os::raw::c_void,
    pub queued: u64,
    pub submitted: u64,
    pub launchType: u8,
    pub isSharedMemoryCarveoutRequested: u8,
    pub sharedMemoryCarveoutRequested: u8,
    pub padding: u8,
    pub sharedMemoryExecuted: u32,
    pub graphNodeId: u64,
    pub shmemLimitConfig: CUpti_FuncShmemLimitConfig,
    pub graphId: u32,
    pub pAccessPolicyWindow: *mut CUaccessPolicyWindow,
    pub channelID: u32,
    pub channelType: CUpti_ChannelType,
    pub clusterX: u32,
    pub clusterY: u32,
    pub clusterZ: u32,
    pub clusterSchedulingPolicy: u32,
    pub localMemoryTotal_v2: u64,
    pub maxPotentialClusterSize: u32,
    pub maxActiveClusters: u32,
    pub isDeviceLaunched: u8,
    pub padding3: [u8; 7usize],
    pub priority: i32,
    pub padding4: u32,
    pub executionModel: u32,
    pub padding5: u32,
    pub sourceGraphId: u32,
    pub padding6: u32,
    pub sourceGraphNodeId: u64,
}
#[repr(C)]
#[derive(Copy, Clone)]
pub union CUpti_ActivityKernel13__bindgen_ty_1 {
    pub both: u8,
    pub config: CUpti_ActivityKernel13__bindgen_ty_1__bindgen_ty_1,
}
#[repr(C)]
#[derive(Debug, Default, Copy, Clone)]
pub struct CUpti_ActivityKernel13__bindgen_ty_1__bindgen_ty_1 {
    pub _bitfield_align_1: [u8; 0],
    pub _bitfield_1: __BindgenBitfieldUnit<[u8; 1usize]>,
}
impl CUpti_ActivityKernel13__bindgen_ty_1__bindgen_ty_1 {
    #[inline]
    pub fn requested(&self) -> u8 {
        unsafe { ::std::mem::transmute(self._bitfield_1.get(0usize, 4u8) as u8) }
    }
    #[inline]
    pub fn set_requested(&mut self, val: u8) {
        unsafe {
            let val: u8 = ::std::mem::transmute(val);
            self._bitfield_1.set(0usize, 4u8, val as u64)
        }
    }
    #[inline]
    pub unsafe fn requested_raw(this: *const Self) -> u8 {
        unsafe {
            ::std::mem::transmute(<__BindgenBitfieldUnit<[u8; 1usize]>>::raw_get(
                ::std::ptr::addr_of!((*this)._bitfield_1),
                0usize,
                4u8,
            ) as u8)
        }
    }
    #[inline]
    pub unsafe fn set_requested_raw(this: *mut Self, val: u8) {
        unsafe {
            let val: u8 = ::std::mem::transmute(val);
            <__BindgenBitfieldUnit<[u8; 1usize]>>::raw_set(
                ::std::ptr::addr_of_mut!((*this)._bitfield_1),
                0usize,
                4u8,
                val as u64,
            )
        }
    }
    #[inline]
    pub fn executed(&self) -> u8 {
        unsafe { ::std::mem::transmute(self._bitfield_1.get(4usize, 4u8) as u8) }
    }
    #[inline]
    pub fn set_executed(&mut self, val: u8) {
        unsafe {
            let val: u8 = ::std::mem::transmute(val);
            self._bitfield_1.set(4usize, 4u8, val as u64)
        }
    }
    #[inline]
    pub unsafe fn executed_raw(this: *const Self) -> u8 {
        unsafe {
            ::std::mem::transmute(<__BindgenBitfieldUnit<[u8; 1usize]>>::raw_get(
                ::std::ptr::addr_of!((*this)._bitfield_1),
                4usize,
                4u8,
            ) as u8)
        }
    }
    #[inline]
    pub unsafe fn set_executed_raw(this: *mut Self, val: u8) {
        unsafe {
            let val: u8 = ::std::mem::transmute(val);
            <__BindgenBitfieldUnit<[u8; 1usize]>>::raw_set(
                ::std::ptr::addr_of_mut!((*this)._bitfield_1),
                4usize,
                4u8,
                val as u64,
            )
        }
    }
    #[inline]
    pub fn new_bitfield_1(requested: u8, executed: u8) -> __BindgenBitfieldUnit<[u8; 1usize]> {
        let mut __bindgen_bitfield_unit: __BindgenBitfieldUnit<[u8; 1usize]> = Default::default();
        __bindgen_bitfield_unit.set(0usize, 4u8, {
            let requested: u8 = unsafe { ::std::mem::transmute(requested) };
            requested as u64
        });
        __bindgen_bitfield_unit.set(4usize, 4u8, {
            let executed: u8 = unsafe { ::std::mem::transmute(executed) };
            executed as u64
        });
        __bindgen_bitfield_unit
    }
}
impl Default for CUpti_ActivityKernel13__bindgen_ty_1 {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
impl Default for CUpti_ActivityKernel13 {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
pub const KERNEL_FIELD_KIND: CUpti_ActivityKernelFieldIds = 0;
pub const KERNEL_FIELD_CACHE_CONFIG_REQUESTED: CUpti_ActivityKernelFieldIds = 1;
pub const KERNEL_FIELD_CACHE_CONFIG_EXECUTED: CUpti_ActivityKernelFieldIds = 2;
pub const KERNEL_FIELD_SHARED_MEMORY_CONFIG: CUpti_ActivityKernelFieldIds = 3;
pub const KERNEL_FIELD_REGISTERS_PER_THREAD: CUpti_ActivityKernelFieldIds = 4;
pub const KERNEL_FIELD_PARTITIONED_GLOBAL_CACHE_REQUESTED: CUpti_ActivityKernelFieldIds = 5;
pub const KERNEL_FIELD_PARTITIONED_GLOBAL_CACHE_EXECUTED: CUpti_ActivityKernelFieldIds = 6;
pub const KERNEL_FIELD_START: CUpti_ActivityKernelFieldIds = 7;
pub const KERNEL_FIELD_END: CUpti_ActivityKernelFieldIds = 8;
pub const KERNEL_FIELD_COMPLETED: CUpti_ActivityKernelFieldIds = 9;
pub const KERNEL_FIELD_DEVICE_ID: CUpti_ActivityKernelFieldIds = 10;
pub const KERNEL_FIELD_CONTEXT_ID: CUpti_ActivityKernelFieldIds = 11;
pub const KERNEL_FIELD_STREAM_ID: CUpti_ActivityKernelFieldIds = 12;
pub const KERNEL_FIELD_GRID_X: CUpti_ActivityKernelFieldIds = 13;
pub const KERNEL_FIELD_GRID_Y: CUpti_ActivityKernelFieldIds = 14;
pub const KERNEL_FIELD_GRID_Z: CUpti_ActivityKernelFieldIds = 15;
pub const KERNEL_FIELD_BLOCK_X: CUpti_ActivityKernelFieldIds = 16;
pub const KERNEL_FIELD_BLOCK_Y: CUpti_ActivityKernelFieldIds = 17;
pub const KERNEL_FIELD_BLOCK_Z: CUpti_ActivityKernelFieldIds = 18;
pub const KERNEL_FIELD_STATIC_SHARED_MEMORY: CUpti_ActivityKernelFieldIds = 19;
pub const KERNEL_FIELD_DYNAMIC_SHARED_MEMORY: CUpti_ActivityKernelFieldIds = 20;
pub const KERNEL_FIELD_LOCAL_MEMORY_PER_THREAD: CUpti_ActivityKernelFieldIds = 21;
pub const KERNEL_FIELD_CORRELATION_ID: CUpti_ActivityKernelFieldIds = 22;
pub const KERNEL_FIELD_GRID_ID: CUpti_ActivityKernelFieldIds = 23;
pub const KERNEL_FIELD_NAME: CUpti_ActivityKernelFieldIds = 24;
pub const KERNEL_FIELD_QUEUED: CUpti_ActivityKernelFieldIds = 25;
pub const KERNEL_FIELD_SUBMITTED: CUpti_ActivityKernelFieldIds = 26;
pub const KERNEL_FIELD_LAUNCH_TYPE: CUpti_ActivityKernelFieldIds = 27;
pub const KERNEL_FIELD_IS_SHARED_MEMORY_CARVEOUT_REQUESTED: CUpti_ActivityKernelFieldIds = 28;
pub const KERNEL_FIELD_SHARED_MEMORY_CARVEOUT_REQUESTED: CUpti_ActivityKernelFieldIds = 29;
pub const KERNEL_FIELD_SHARED_MEMORY_EXECUTED: CUpti_ActivityKernelFieldIds = 30;
pub const KERNEL_FIELD_GRAPH_NODE_ID: CUpti_ActivityKernelFieldIds = 31;
pub const KERNEL_FIELD_SHMEM_LIMIT_CONFIG: CUpti_ActivityKernelFieldIds = 32;
pub const KERNEL_FIELD_GRAPH_ID: CUpti_ActivityKernelFieldIds = 33;
pub const KERNEL_FIELD_ACCESS_POLICY_WINDOW: CUpti_ActivityKernelFieldIds = 34;
pub const KERNEL_FIELD_CHANNEL_ID: CUpti_ActivityKernelFieldIds = 35;
pub const KERNEL_FIELD_CHANNEL_TYPE: CUpti_ActivityKernelFieldIds = 36;
pub const KERNEL_FIELD_CLUSTER_X: CUpti_ActivityKernelFieldIds = 37;
pub const KERNEL_FIELD_CLUSTER_Y: CUpti_ActivityKernelFieldIds = 38;
pub const KERNEL_FIELD_CLUSTER_Z: CUpti_ActivityKernelFieldIds = 39;
pub const KERNEL_FIELD_CLUSTER_SCHEDULING_POLICY: CUpti_ActivityKernelFieldIds = 40;
pub const KERNEL_FIELD_LOCAL_MEMORY_TOTAL: CUpti_ActivityKernelFieldIds = 41;
pub const KERNEL_FIELD_MAX_POTENTIAL_CLUSTER_SIZE: CUpti_ActivityKernelFieldIds = 42;
pub const KERNEL_FIELD_MAX_ACTIVE_CLUSTERS: CUpti_ActivityKernelFieldIds = 43;
pub const KERNEL_FIELD_IS_DEVICE_LAUNCHED: CUpti_ActivityKernelFieldIds = 44;
pub const KERNEL_FIELD_LAUNCH_PRIORITY: CUpti_ActivityKernelFieldIds = 45;
pub const KERNEL_FIELD_EXECUTION_MODEL: CUpti_ActivityKernelFieldIds = 46;
pub const KERNEL_FIELD_SOURCE_GRAPH_ID: CUpti_ActivityKernelFieldIds = 47;
pub const KERNEL_FIELD_SOURCE_GRAPH_NODE_ID: CUpti_ActivityKernelFieldIds = 48;
pub const KERNEL_FIELD_MAX: CUpti_ActivityKernelFieldIds = 49;
pub type CUpti_ActivityKernelFieldIds = ::std::os::raw::c_int;
#[repr(C)]
#[derive(Copy, Clone)]
pub struct CUpti_ActivityCdpKernel {
    pub kind: CUpti_ActivityKind,
    pub cacheConfig: CUpti_ActivityCdpKernel__bindgen_ty_1,
    pub sharedMemoryConfig: u8,
    pub registersPerThread: u16,
    pub start: u64,
    pub end: u64,
    pub deviceId: u32,
    pub contextId: u32,
    pub streamId: u32,
    pub gridX: i32,
    pub gridY: i32,
    pub gridZ: i32,
    pub blockX: i32,
    pub blockY: i32,
    pub blockZ: i32,
    pub staticSharedMemory: i32,
    pub dynamicSharedMemory: i32,
    pub localMemoryPerThread: u32,
    pub localMemoryTotal: u32,
    pub correlationId: u32,
    pub gridId: i64,
    pub parentGridId: i64,
    pub queued: u64,
    pub submitted: u64,
    pub completed: u64,
    pub parentBlockX: u32,
    pub parentBlockY: u32,
    pub parentBlockZ: u32,
    pub pad: u32,
    pub name: *const ::std::os::raw::c_char,
}
#[repr(C)]
#[derive(Copy, Clone)]
pub union CUpti_ActivityCdpKernel__bindgen_ty_1 {
    pub both: u8,
    pub config: CUpti_ActivityCdpKernel__bindgen_ty_1__bindgen_ty_1,
}
#[repr(C)]
#[derive(Debug, Default, Copy, Clone)]
pub struct CUpti_ActivityCdpKernel__bindgen_ty_1__bindgen_ty_1 {
    pub _bitfield_align_1: [u8; 0],
    pub _bitfield_1: __BindgenBitfieldUnit<[u8; 1usize]>,
}
impl CUpti_ActivityCdpKernel__bindgen_ty_1__bindgen_ty_1 {
    #[inline]
    pub fn requested(&self) -> u8 {
        unsafe { ::std::mem::transmute(self._bitfield_1.get(0usize, 4u8) as u8) }
    }
    #[inline]
    pub fn set_requested(&mut self, val: u8) {
        unsafe {
            let val: u8 = ::std::mem::transmute(val);
            self._bitfield_1.set(0usize, 4u8, val as u64)
        }
    }
    #[inline]
    pub unsafe fn requested_raw(this: *const Self) -> u8 {
        unsafe {
            ::std::mem::transmute(<__BindgenBitfieldUnit<[u8; 1usize]>>::raw_get(
                ::std::ptr::addr_of!((*this)._bitfield_1),
                0usize,
                4u8,
            ) as u8)
        }
    }
    #[inline]
    pub unsafe fn set_requested_raw(this: *mut Self, val: u8) {
        unsafe {
            let val: u8 = ::std::mem::transmute(val);
            <__BindgenBitfieldUnit<[u8; 1usize]>>::raw_set(
                ::std::ptr::addr_of_mut!((*this)._bitfield_1),
                0usize,
                4u8,
                val as u64,
            )
        }
    }
    #[inline]
    pub fn executed(&self) -> u8 {
        unsafe { ::std::mem::transmute(self._bitfield_1.get(4usize, 4u8) as u8) }
    }
    #[inline]
    pub fn set_executed(&mut self, val: u8) {
        unsafe {
            let val: u8 = ::std::mem::transmute(val);
            self._bitfield_1.set(4usize, 4u8, val as u64)
        }
    }
    #[inline]
    pub unsafe fn executed_raw(this: *const Self) -> u8 {
        unsafe {
            ::std::mem::transmute(<__BindgenBitfieldUnit<[u8; 1usize]>>::raw_get(
                ::std::ptr::addr_of!((*this)._bitfield_1),
                4usize,
                4u8,
            ) as u8)
        }
    }
    #[inline]
    pub unsafe fn set_executed_raw(this: *mut Self, val: u8) {
        unsafe {
            let val: u8 = ::std::mem::transmute(val);
            <__BindgenBitfieldUnit<[u8; 1usize]>>::raw_set(
                ::std::ptr::addr_of_mut!((*this)._bitfield_1),
                4usize,
                4u8,
                val as u64,
            )
        }
    }
    #[inline]
    pub fn new_bitfield_1(requested: u8, executed: u8) -> __BindgenBitfieldUnit<[u8; 1usize]> {
        let mut __bindgen_bitfield_unit: __BindgenBitfieldUnit<[u8; 1usize]> = Default::default();
        __bindgen_bitfield_unit.set(0usize, 4u8, {
            let requested: u8 = unsafe { ::std::mem::transmute(requested) };
            requested as u64
        });
        __bindgen_bitfield_unit.set(4usize, 4u8, {
            let executed: u8 = unsafe { ::std::mem::transmute(executed) };
            executed as u64
        });
        __bindgen_bitfield_unit
    }
}
impl Default for CUpti_ActivityCdpKernel__bindgen_ty_1 {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
impl Default for CUpti_ActivityCdpKernel {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_ActivityPreemption {
    pub kind: CUpti_ActivityKind,
    pub preemptionKind: CUpti_ActivityPreemptionKind,
    pub timestamp: u64,
    pub gridId: i64,
    pub blockX: u32,
    pub blockY: u32,
    pub blockZ: u32,
    pub pad: u32,
}
impl Default for CUpti_ActivityPreemption {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_ActivityAPI {
    pub kind: CUpti_ActivityKind,
    pub cbid: CUpti_CallbackId,
    pub start: u64,
    pub end: u64,
    pub processId: u32,
    pub threadId: u32,
    pub correlationId: u32,
    pub returnValue: u32,
}
impl Default for CUpti_ActivityAPI {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
pub const API_FIELD_KIND: CUpti_ActivityApiFieldIds = 0;
pub const API_FIELD_CBID: CUpti_ActivityApiFieldIds = 1;
pub const API_FIELD_START: CUpti_ActivityApiFieldIds = 2;
pub const API_FIELD_END: CUpti_ActivityApiFieldIds = 3;
pub const API_FIELD_PROCESS_ID: CUpti_ActivityApiFieldIds = 4;
pub const API_FIELD_THREAD_ID: CUpti_ActivityApiFieldIds = 5;
pub const API_FIELD_CORRELATION_ID: CUpti_ActivityApiFieldIds = 6;
pub const API_FIELD_RETURN_VALUE: CUpti_ActivityApiFieldIds = 7;
pub const API_FIELD_MAX: CUpti_ActivityApiFieldIds = 8;
pub type CUpti_ActivityApiFieldIds = ::std::os::raw::c_int;
#[repr(C, packed)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_ActivityApiCbidOptions {
    pub structSize: usize,
    pub pCbids: *mut CUpti_CallbackId,
    pub numCbids: usize,
    pub enable: u8,
}
impl Default for CUpti_ActivityApiCbidOptions {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
#[repr(C, packed)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_ActivityApiOptions {
    pub structSize: usize,
    pub pCbidOptions: *mut CUpti_ActivityApiCbidOptions,
}
impl Default for CUpti_ActivityApiOptions {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_ActivityEvent {
    pub kind: CUpti_ActivityKind,
    pub id: CUpti_EventID,
    pub value: u64,
    pub domain: CUpti_EventDomainID,
    pub correlationId: u32,
}
impl Default for CUpti_ActivityEvent {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_ActivityEventInstance {
    pub kind: CUpti_ActivityKind,
    pub id: CUpti_EventID,
    pub domain: CUpti_EventDomainID,
    pub instance: u32,
    pub value: u64,
    pub correlationId: u32,
    pub pad: u32,
}
impl Default for CUpti_ActivityEventInstance {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
#[repr(C)]
#[derive(Copy, Clone)]
pub struct CUpti_ActivityMetric {
    pub kind: CUpti_ActivityKind,
    pub id: CUpti_MetricID,
    pub value: CUpti_MetricValue,
    pub correlationId: u32,
    pub flags: u8,
    pub pad: [u8; 3usize],
}
impl Default for CUpti_ActivityMetric {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
#[repr(C)]
#[derive(Copy, Clone)]
pub struct CUpti_ActivityMetricInstance {
    pub kind: CUpti_ActivityKind,
    pub id: CUpti_MetricID,
    pub value: CUpti_MetricValue,
    pub instance: u32,
    pub correlationId: u32,
    pub flags: u8,
    pub pad: [u8; 7usize],
}
impl Default for CUpti_ActivityMetricInstance {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_ActivitySourceLocator {
    pub kind: CUpti_ActivityKind,
    pub id: u32,
    pub lineNumber: u32,
    pub pad: u32,
    pub fileName: *const ::std::os::raw::c_char,
}
impl Default for CUpti_ActivitySourceLocator {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_ActivityGlobalAccess3 {
    pub kind: CUpti_ActivityKind,
    pub flags: CUpti_ActivityFlag,
    pub sourceLocatorId: u32,
    pub correlationId: u32,
    pub functionId: u32,
    pub executed: u32,
    pub pcOffset: u64,
    pub threadsExecuted: u64,
    pub l2_transactions: u64,
    pub theoreticalL2Transactions: u64,
}
impl Default for CUpti_ActivityGlobalAccess3 {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_ActivityBranch2 {
    pub kind: CUpti_ActivityKind,
    pub sourceLocatorId: u32,
    pub correlationId: u32,
    pub functionId: u32,
    pub pcOffset: u32,
    pub diverged: u32,
    pub threadsExecuted: u64,
    pub executed: u32,
    pub pad: u32,
}
impl Default for CUpti_ActivityBranch2 {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_ActivityDevice6 {
    pub kind: CUpti_ActivityKind,
    pub flags: CUpti_ActivityFlag,
    pub globalMemoryBandwidth: u64,
    pub globalMemorySize: u64,
    pub constantMemorySize: u32,
    pub l2CacheSize: u32,
    pub numThreadsPerWarp: u32,
    pub coreClockRate: u32,
    pub numMemcpyEngines: u32,
    pub numMultiprocessors: u32,
    pub maxIPC: u32,
    pub maxWarpsPerMultiprocessor: u32,
    pub maxBlocksPerMultiprocessor: u32,
    pub maxSharedMemoryPerMultiprocessor: u32,
    pub maxRegistersPerMultiprocessor: u32,
    pub maxRegistersPerBlock: u32,
    pub maxSharedMemoryPerBlock: u32,
    pub maxThreadsPerBlock: u32,
    pub maxBlockDimX: u32,
    pub maxBlockDimY: u32,
    pub maxBlockDimZ: u32,
    pub maxGridDimX: u32,
    pub maxGridDimY: u32,
    pub maxGridDimZ: u32,
    pub computeCapabilityMajor: u32,
    pub computeCapabilityMinor: u32,
    pub id: u32,
    pub eccEnabled: u32,
    pub uuid: CUuuid,
    pub name: *const ::std::os::raw::c_char,
    pub isCudaVisible: u8,
    pub isMigEnabled: u8,
    pub reserved: [u8; 6usize],
    pub gpuInstanceId: u32,
    pub computeInstanceId: u32,
    pub migUuid: CUuuid,
    pub isNumaNode: u32,
    pub numaId: u32,
    pub numTpcs: u32,
    pub reserved0: u32,
}
impl Default for CUpti_ActivityDevice6 {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
pub const DEVICE_FIELD_KIND: CUpti_ActivityDeviceFieldIds = 0;
pub const DEVICE_FIELD_FLAGS: CUpti_ActivityDeviceFieldIds = 1;
pub const DEVICE_FIELD_GLOBAL_MEMORY_BANDWIDTH: CUpti_ActivityDeviceFieldIds = 2;
pub const DEVICE_FIELD_GLOBAL_MEMORY_SIZE: CUpti_ActivityDeviceFieldIds = 3;
pub const DEVICE_FIELD_CONSTANT_MEMORY_SIZE: CUpti_ActivityDeviceFieldIds = 4;
pub const DEVICE_FIELD_L2_CACHE_SIZE: CUpti_ActivityDeviceFieldIds = 5;
pub const DEVICE_FIELD_NUM_THREADS_PER_WARP: CUpti_ActivityDeviceFieldIds = 6;
pub const DEVICE_FIELD_CORE_CLOCK_RATE: CUpti_ActivityDeviceFieldIds = 7;
pub const DEVICE_FIELD_NUM_MEMCPY_ENGINES: CUpti_ActivityDeviceFieldIds = 8;
pub const DEVICE_FIELD_NUM_MULTIPROCESSORS: CUpti_ActivityDeviceFieldIds = 9;
pub const DEVICE_FIELD_MAX_IPC: CUpti_ActivityDeviceFieldIds = 10;
pub const DEVICE_FIELD_MAX_WARPS_PER_MULTIPROCESSOR: CUpti_ActivityDeviceFieldIds = 11;
pub const DEVICE_FIELD_MAX_BLOCKS_PER_MULTIPROCESSOR: CUpti_ActivityDeviceFieldIds = 12;
pub const DEVICE_FIELD_MAX_SHARED_MEMORY_PER_MULTIPROCESSOR: CUpti_ActivityDeviceFieldIds = 13;
pub const DEVICE_FIELD_MAX_REGISTERS_PER_MULTIPROCESSOR: CUpti_ActivityDeviceFieldIds = 14;
pub const DEVICE_FIELD_MAX_REGISTERS_PER_BLOCK: CUpti_ActivityDeviceFieldIds = 15;
pub const DEVICE_FIELD_MAX_SHARED_MEMORY_PER_BLOCK: CUpti_ActivityDeviceFieldIds = 16;
pub const DEVICE_FIELD_MAX_THREADS_PER_BLOCK: CUpti_ActivityDeviceFieldIds = 17;
pub const DEVICE_FIELD_MAX_BLOCK_DIM_X: CUpti_ActivityDeviceFieldIds = 18;
pub const DEVICE_FIELD_MAX_BLOCK_DIM_Y: CUpti_ActivityDeviceFieldIds = 19;
pub const DEVICE_FIELD_MAX_BLOCK_DIM_Z: CUpti_ActivityDeviceFieldIds = 20;
pub const DEVICE_FIELD_MAX_GRID_DIM_X: CUpti_ActivityDeviceFieldIds = 21;
pub const DEVICE_FIELD_MAX_GRID_DIM_Y: CUpti_ActivityDeviceFieldIds = 22;
pub const DEVICE_FIELD_MAX_GRID_DIM_Z: CUpti_ActivityDeviceFieldIds = 23;
pub const DEVICE_FIELD_COMPUTE_CAPABILITY_MAJOR: CUpti_ActivityDeviceFieldIds = 24;
pub const DEVICE_FIELD_COMPUTE_CAPABILITY_MINOR: CUpti_ActivityDeviceFieldIds = 25;
pub const DEVICE_FIELD_ID: CUpti_ActivityDeviceFieldIds = 26;
pub const DEVICE_FIELD_ECC_ENABLED: CUpti_ActivityDeviceFieldIds = 27;
pub const DEVICE_FIELD_UUID: CUpti_ActivityDeviceFieldIds = 28;
pub const DEVICE_FIELD_NAME: CUpti_ActivityDeviceFieldIds = 29;
pub const DEVICE_FIELD_IS_CUDA_VISIBLE: CUpti_ActivityDeviceFieldIds = 30;
pub const DEVICE_FIELD_IS_MIG_ENABLED: CUpti_ActivityDeviceFieldIds = 31;
pub const DEVICE_FIELD_GPU_INSTANCE_ID: CUpti_ActivityDeviceFieldIds = 32;
pub const DEVICE_FIELD_COMPUTE_INSTANCE_ID: CUpti_ActivityDeviceFieldIds = 33;
pub const DEVICE_FIELD_MIG_UUID: CUpti_ActivityDeviceFieldIds = 34;
pub const DEVICE_FIELD_IS_NUMA_NODE: CUpti_ActivityDeviceFieldIds = 35;
pub const DEVICE_FIELD_NUMA_ID: CUpti_ActivityDeviceFieldIds = 36;
pub const DEVICE_FIELD_NUM_TPCS: CUpti_ActivityDeviceFieldIds = 37;
pub const DEVICE_FIELD_MAX: CUpti_ActivityDeviceFieldIds = 38;
pub type CUpti_ActivityDeviceFieldIds = ::std::os::raw::c_int;
#[repr(C)]
#[repr(align(8))]
#[derive(Copy, Clone)]
pub struct CUpti_ActivityDeviceAttribute {
    pub kind: CUpti_ActivityKind,
    pub flags: CUpti_ActivityFlag,
    pub deviceId: u32,
    pub attribute: CUpti_ActivityDeviceAttribute__bindgen_ty_1,
    pub value: CUpti_ActivityDeviceAttribute__bindgen_ty_2,
}
#[repr(C, packed)]
#[derive(Copy, Clone)]
pub union CUpti_ActivityDeviceAttribute__bindgen_ty_1 {
    pub cu: CUdevice_attribute,
    pub cupti: CUpti_DeviceAttribute,
}
impl Default for CUpti_ActivityDeviceAttribute__bindgen_ty_1 {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
#[repr(C, packed)]
#[derive(Copy, Clone)]
pub union CUpti_ActivityDeviceAttribute__bindgen_ty_2 {
    pub vDouble: f64,
    pub vUint32: u32,
    pub vUint64: u64,
    pub vInt32: i32,
    pub vInt64: i64,
}
impl Default for CUpti_ActivityDeviceAttribute__bindgen_ty_2 {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
impl Default for CUpti_ActivityDeviceAttribute {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_ActivityContext4 {
    pub kind: CUpti_ActivityKind,
    pub contextId: u32,
    pub deviceId: u32,
    pub computeApiKind: u16,
    pub nullStreamId: u16,
    pub parentContextId: u32,
    pub isGreenContext: u8,
    pub padding: u8,
    pub numMultiprocessors: u16,
    pub cigMode: CUpti_ContextCigMode,
    pub padding2: u32,
    pub processId: u64,
}
impl Default for CUpti_ActivityContext4 {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
pub const CONTEXT_FIELD_KIND: CUpti_ActivityContextFieldIds = 0;
pub const CONTEXT_FIELD_CONTEXT_ID: CUpti_ActivityContextFieldIds = 1;
pub const CONTEXT_FIELD_DEVICE_ID: CUpti_ActivityContextFieldIds = 2;
pub const CONTEXT_FIELD_COMPUTE_API_KIND: CUpti_ActivityContextFieldIds = 3;
pub const CONTEXT_FIELD_NULL_STREAM_ID: CUpti_ActivityContextFieldIds = 4;
pub const CONTEXT_FIELD_PARENT_CONTEXT_ID: CUpti_ActivityContextFieldIds = 5;
pub const CONTEXT_FIELD_IS_GREEN_CONTEXT: CUpti_ActivityContextFieldIds = 6;
pub const CONTEXT_FIELD_NUM_MULTIPROCESSORS: CUpti_ActivityContextFieldIds = 7;
pub const CONTEXT_FIELD_CIG_MODE: CUpti_ActivityContextFieldIds = 8;
pub const CONTEXT_FIELD_PROCESS_ID: CUpti_ActivityContextFieldIds = 9;
pub const CONTEXT_FIELD_MAX: CUpti_ActivityContextFieldIds = 10;
pub type CUpti_ActivityContextFieldIds = ::std::os::raw::c_int;
#[repr(C)]
#[derive(Copy, Clone)]
pub struct CUpti_ActivityName {
    pub kind: CUpti_ActivityKind,
    pub objectKind: CUpti_ActivityObjectKind,
    pub objectId: CUpti_ActivityObjectKindId,
    pub pad: u32,
    pub name: *const ::std::os::raw::c_char,
}
impl Default for CUpti_ActivityName {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
pub const NAME_FIELD_KIND: CUpti_ActivityNameFieldIds = 0;
pub const NAME_FIELD_OBJECT_KIND: CUpti_ActivityNameFieldIds = 1;
pub const NAME_FIELD_OBJECT_ID: CUpti_ActivityNameFieldIds = 2;
pub const NAME_FIELD_NAME: CUpti_ActivityNameFieldIds = 3;
pub const NAME_FIELD_MAX: CUpti_ActivityNameFieldIds = 4;
pub type CUpti_ActivityNameFieldIds = ::std::os::raw::c_int;
#[repr(C)]
#[derive(Copy, Clone)]
pub struct CUpti_ActivityMarker2 {
    pub kind: CUpti_ActivityKind,
    pub flags: CUpti_ActivityFlag,
    pub timestamp: u64,
    pub id: u32,
    pub objectKind: CUpti_ActivityObjectKind,
    pub objectId: CUpti_ActivityObjectKindId,
    pub pad: u32,
    pub name: *const ::std::os::raw::c_char,
    pub domain: *const ::std::os::raw::c_char,
}
impl Default for CUpti_ActivityMarker2 {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
pub const MARKER_FIELD_KIND: CUpti_ActivityMarkerFieldIds = 0;
pub const MARKER_FIELD_FLAGS: CUpti_ActivityMarkerFieldIds = 1;
pub const MARKER_FIELD_TIMESTAMP: CUpti_ActivityMarkerFieldIds = 2;
pub const MARKER_FIELD_ID: CUpti_ActivityMarkerFieldIds = 3;
pub const MARKER_FIELD_PROCESS_ID: CUpti_ActivityMarkerFieldIds = 4;
pub const MARKER_FIELD_THREAD_ID: CUpti_ActivityMarkerFieldIds = 5;
pub const MARKER_FIELD_NAME: CUpti_ActivityMarkerFieldIds = 6;
pub const MARKER_FIELD_DOMAIN: CUpti_ActivityMarkerFieldIds = 7;
pub const MARKER_FIELD_MAX: CUpti_ActivityMarkerFieldIds = 8;
pub type CUpti_ActivityMarkerFieldIds = ::std::os::raw::c_int;
#[repr(C)]
#[derive(Copy, Clone)]
pub struct CUpti_ActivityMarkerData2 {
    pub kind: CUpti_ActivityKind,
    pub flags: CUpti_ActivityFlag,
    pub id: u32,
    pub payloadKind: CUpti_MetricValueKind,
    pub payload: CUpti_MetricValue,
    pub color: u32,
    pub category: u32,
    pub cuptiDomainId: u32,
    pub padding: u32,
}
impl Default for CUpti_ActivityMarkerData2 {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
pub const MARKER_DATA_FIELD_KIND: CUpti_ActivityMarkerDataFieldIds = 0;
pub const MARKER_DATA_FIELD_FLAGS: CUpti_ActivityMarkerDataFieldIds = 1;
pub const MARKER_DATA_FIELD_ID: CUpti_ActivityMarkerDataFieldIds = 2;
pub const MARKER_DATA_FIELD_PAYLOAD_KIND: CUpti_ActivityMarkerDataFieldIds = 3;
pub const MARKER_DATA_FIELD_PAYLOAD: CUpti_ActivityMarkerDataFieldIds = 4;
pub const MARKER_DATA_FIELD_COLOR: CUpti_ActivityMarkerDataFieldIds = 5;
pub const MARKER_DATA_FIELD_CATEGORY: CUpti_ActivityMarkerDataFieldIds = 6;
pub const MARKER_DATA_FIELD_CUPTI_DOMAIN_ID: CUpti_ActivityMarkerDataFieldIds = 7;
pub const MARKER_DATA_FIELD_MAX: CUpti_ActivityMarkerDataFieldIds = 8;
pub type CUpti_ActivityMarkerDataFieldIds = ::std::os::raw::c_int;
#[repr(C)]
#[derive(Copy, Clone)]
pub struct CUpti_ActivityOverhead3 {
    pub kind: CUpti_ActivityKind,
    pub overheadKind: CUpti_ActivityOverheadKind,
    pub objectKind: CUpti_ActivityObjectKind,
    pub objectId: CUpti_ActivityObjectKindId,
    pub start: u64,
    pub end: u64,
    pub correlationId: u32,
    pub reserved0: u32,
    pub overheadData: *mut ::std::os::raw::c_void,
}
impl Default for CUpti_ActivityOverhead3 {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
pub const OVERHEAD_FIELD_KIND: CUpti_ActivityOverheadFieldIds = 0;
pub const OVERHEAD_FIELD_OVERHEAD_KIND: CUpti_ActivityOverheadFieldIds = 1;
pub const OVERHEAD_FIELD_PROCESS_ID: CUpti_ActivityOverheadFieldIds = 2;
pub const OVERHEAD_FIELD_THREAD_ID: CUpti_ActivityOverheadFieldIds = 3;
pub const OVERHEAD_FIELD_START: CUpti_ActivityOverheadFieldIds = 4;
pub const OVERHEAD_FIELD_END: CUpti_ActivityOverheadFieldIds = 5;
pub const OVERHEAD_FIELD_CORRELATION_ID: CUpti_ActivityOverheadFieldIds = 6;
pub const OVERHEAD_FIELD_OVERHEAD_DATA: CUpti_ActivityOverheadFieldIds = 7;
pub const OVERHEAD_FIELD_MAX: CUpti_ActivityOverheadFieldIds = 8;
pub type CUpti_ActivityOverheadFieldIds = ::std::os::raw::c_int;
#[repr(C, packed)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_ActivityEnvironmentSpeed {
    pub smClock: u32,
    pub memoryClock: u32,
    pub pcieLinkGen: u32,
    pub pcieLinkWidth: u32,
    pub clocksThrottleReasons: CUpti_EnvironmentClocksThrottleReason,
}
impl Default for CUpti_ActivityEnvironmentSpeed {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
#[repr(C, packed)]
#[derive(Debug, Default, Copy, Clone)]
pub struct CUpti_ActivityEnvironmentTemperature {
    pub gpuTemperature: u32,
}
#[repr(C, packed)]
#[derive(Debug, Default, Copy, Clone)]
pub struct CUpti_ActivityEnvironmentPower {
    pub power: u32,
    pub powerLimit: u32,
}
#[repr(C, packed)]
#[derive(Debug, Default, Copy, Clone)]
pub struct CUpti_ActivityEnvironmentCooling {
    pub fanSpeed: u32,
}
#[repr(C)]
#[derive(Copy, Clone)]
pub struct CUpti_ActivityEnvironment {
    pub kind: CUpti_ActivityKind,
    pub deviceId: u32,
    pub timestamp: u64,
    pub environmentKind: CUpti_ActivityEnvironmentKind,
    pub data: CUpti_ActivityEnvironment__bindgen_ty_1,
}
#[repr(C)]
#[derive(Copy, Clone)]
pub union CUpti_ActivityEnvironment__bindgen_ty_1 {
    pub speed: CUpti_ActivityEnvironmentSpeed,
    pub temperature: CUpti_ActivityEnvironmentTemperature,
    pub power: CUpti_ActivityEnvironmentPower,
    pub cooling: CUpti_ActivityEnvironmentCooling,
}
impl Default for CUpti_ActivityEnvironment__bindgen_ty_1 {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
impl Default for CUpti_ActivityEnvironment {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
pub const ENVIRONMENT_FIELD_KIND: CUpti_ActivityEnvironmentFieldIds = 0;
pub const ENVIRONMENT_FIELD_DEVICE_ID: CUpti_ActivityEnvironmentFieldIds = 1;
pub const ENVIRONMENT_FIELD_TIMESTAMP: CUpti_ActivityEnvironmentFieldIds = 2;
pub const ENVIRONMENT_FIELD_ENVIRONMENT_KIND: CUpti_ActivityEnvironmentFieldIds = 3;
pub const ENVIRONMENT_FIELD_ENVIRONMENT_KIND_DATA: CUpti_ActivityEnvironmentFieldIds = 4;
pub const ENVIRONMENT_FIELD_MAX: CUpti_ActivityEnvironmentFieldIds = 5;
pub type CUpti_ActivityEnvironmentFieldIds = ::std::os::raw::c_int;
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_ActivityInstructionExecution {
    pub kind: CUpti_ActivityKind,
    pub flags: CUpti_ActivityFlag,
    pub sourceLocatorId: u32,
    pub correlationId: u32,
    pub functionId: u32,
    pub pcOffset: u32,
    pub threadsExecuted: u64,
    pub notPredOffThreadsExecuted: u64,
    pub executed: u32,
    pub pad: u32,
}
impl Default for CUpti_ActivityInstructionExecution {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_ActivityPCSampling3 {
    pub kind: CUpti_ActivityKind,
    pub flags: CUpti_ActivityFlag,
    pub sourceLocatorId: u32,
    pub correlationId: u32,
    pub functionId: u32,
    pub latencySamples: u32,
    pub samples: u32,
    pub stallReason: CUpti_ActivityPCSamplingStallReason,
    pub pcOffset: u64,
}
impl Default for CUpti_ActivityPCSampling3 {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_ActivityPCSamplingRecordInfo {
    pub kind: CUpti_ActivityKind,
    pub correlationId: u32,
    pub totalSamples: u64,
    pub droppedSamples: u64,
    pub samplingPeriodInCycles: u64,
}
impl Default for CUpti_ActivityPCSamplingRecordInfo {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_ActivityUnifiedMemoryCounter3 {
    pub kind: CUpti_ActivityKind,
    pub counterKind: CUpti_ActivityUnifiedMemoryCounterKind,
    pub value: u64,
    pub start: u64,
    pub end: u64,
    pub address: u64,
    pub srcId: u32,
    pub dstId: u32,
    pub streamId: u32,
    pub processId: u32,
    pub flags: u32,
    pub pad: u32,
    pub processors: [u64; 5usize],
}
impl Default for CUpti_ActivityUnifiedMemoryCounter3 {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
pub const UVM_COUNTER_FIELD_KIND: CUpti_ActivityUvmCounterFieldIds = 0;
pub const UVM_COUNTER_FIELD_COUNTER_KIND: CUpti_ActivityUvmCounterFieldIds = 1;
pub const UVM_COUNTER_FIELD_VALUE: CUpti_ActivityUvmCounterFieldIds = 2;
pub const UVM_COUNTER_FIELD_START: CUpti_ActivityUvmCounterFieldIds = 3;
pub const UVM_COUNTER_FIELD_END: CUpti_ActivityUvmCounterFieldIds = 4;
pub const UVM_COUNTER_FIELD_ADDRESS: CUpti_ActivityUvmCounterFieldIds = 5;
pub const UVM_COUNTER_FIELD_SRC_ID: CUpti_ActivityUvmCounterFieldIds = 6;
pub const UVM_COUNTER_FIELD_DST_ID: CUpti_ActivityUvmCounterFieldIds = 7;
pub const UVM_COUNTER_FIELD_STREAM_ID: CUpti_ActivityUvmCounterFieldIds = 8;
pub const UVM_COUNTER_FIELD_PROCESS_ID: CUpti_ActivityUvmCounterFieldIds = 9;
pub const UVM_COUNTER_FIELD_FLAGS: CUpti_ActivityUvmCounterFieldIds = 10;
pub const UVM_COUNTER_FIELD_PROCESSORS: CUpti_ActivityUvmCounterFieldIds = 11;
pub const UVM_COUNTER_FIELD_MAX: CUpti_ActivityUvmCounterFieldIds = 12;
pub type CUpti_ActivityUvmCounterFieldIds = ::std::os::raw::c_int;
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_ActivityFunction {
    pub kind: CUpti_ActivityKind,
    pub id: u32,
    pub contextId: u32,
    pub moduleId: u32,
    pub functionIndex: u32,
    pub pad: u32,
    pub name: *const ::std::os::raw::c_char,
}
impl Default for CUpti_ActivityFunction {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_ActivityModule {
    pub kind: CUpti_ActivityKind,
    pub contextId: u32,
    pub id: u32,
    pub cubinSize: u32,
    pub cubin: *const ::std::os::raw::c_void,
}
impl Default for CUpti_ActivityModule {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_ActivitySharedAccess {
    pub kind: CUpti_ActivityKind,
    pub flags: CUpti_ActivityFlag,
    pub sourceLocatorId: u32,
    pub correlationId: u32,
    pub functionId: u32,
    pub pcOffset: u32,
    pub threadsExecuted: u64,
    pub sharedTransactions: u64,
    pub theoreticalSharedTransactions: u64,
    pub executed: u32,
    pub pad: u32,
}
impl Default for CUpti_ActivitySharedAccess {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_ActivityCudaEvent2 {
    pub kind: CUpti_ActivityKind,
    pub correlationId: u32,
    pub contextId: u32,
    pub streamId: u32,
    pub eventId: u32,
    pub pad: u32,
    pub deviceId: u32,
    pub pad2: u32,
    pub reserved0: *mut ::std::os::raw::c_void,
    pub deviceTimestamp: u64,
    pub cudaEventSyncId: u64,
}
impl Default for CUpti_ActivityCudaEvent2 {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
pub const CUDA_EVENT_FIELD_KIND: CUpti_ActivityCudaEventFieldIds = 0;
pub const CUDA_EVENT_FIELD_CORRELATION_ID: CUpti_ActivityCudaEventFieldIds = 1;
pub const CUDA_EVENT_FIELD_CONTEXT_ID: CUpti_ActivityCudaEventFieldIds = 2;
pub const CUDA_EVENT_FIELD_STREAM_ID: CUpti_ActivityCudaEventFieldIds = 3;
pub const CUDA_EVENT_FIELD_EVENT_ID: CUpti_ActivityCudaEventFieldIds = 4;
pub const CUDA_EVENT_FIELD_DEVICE_ID: CUpti_ActivityCudaEventFieldIds = 5;
pub const CUDA_EVENT_FIELD_DEVICE_TIMESTAMP: CUpti_ActivityCudaEventFieldIds = 6;
pub const CUDA_EVENT_FIELD_CUDA_EVENT_SYNC_ID: CUpti_ActivityCudaEventFieldIds = 7;
pub const CUDA_EVENT_FIELD_MAX: CUpti_ActivityCudaEventFieldIds = 8;
pub type CUpti_ActivityCudaEventFieldIds = ::std::os::raw::c_int;
#[repr(C)]
#[repr(align(8))]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_ActivityStream {
    pub kind: CUpti_ActivityKind,
    pub contextId: u32,
    pub streamId: u32,
    pub priority: u32,
    pub flag: CUpti_ActivityStreamFlag,
    pub correlationId: u32,
}
impl Default for CUpti_ActivityStream {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
pub const STREAM_FIELD_KIND: CUpti_ActivityStreamFieldIds = 0;
pub const STREAM_FIELD_CONTEXT_ID: CUpti_ActivityStreamFieldIds = 1;
pub const STREAM_FIELD_STREAM_ID: CUpti_ActivityStreamFieldIds = 2;
pub const STREAM_FIELD_PRIORITY: CUpti_ActivityStreamFieldIds = 3;
pub const STREAM_FIELD_FLAG: CUpti_ActivityStreamFieldIds = 4;
pub const STREAM_FIELD_CORRELATION_ID: CUpti_ActivityStreamFieldIds = 5;
pub const STREAM_FIELD_MAX: CUpti_ActivityStreamFieldIds = 6;
pub type CUpti_ActivityStreamFieldIds = ::std::os::raw::c_int;
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_ActivitySynchronization2 {
    pub kind: CUpti_ActivityKind,
    pub type_: CUpti_ActivitySynchronizationType,
    pub start: u64,
    pub end: u64,
    pub correlationId: u32,
    pub contextId: u32,
    pub streamId: u32,
    pub cudaEventId: u32,
    pub cudaEventSyncId: u64,
    pub returnValue: u32,
    pub pad: u32,
}
impl Default for CUpti_ActivitySynchronization2 {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
pub const SYNCHRONIZATION_FIELD_KIND: CUpti_ActivitySynchronizationFieldIds = 0;
pub const SYNCHRONIZATION_FIELD_TYPE: CUpti_ActivitySynchronizationFieldIds = 1;
pub const SYNCHRONIZATION_FIELD_START: CUpti_ActivitySynchronizationFieldIds = 2;
pub const SYNCHRONIZATION_FIELD_END: CUpti_ActivitySynchronizationFieldIds = 3;
pub const SYNCHRONIZATION_FIELD_CORRELATION_ID: CUpti_ActivitySynchronizationFieldIds = 4;
pub const SYNCHRONIZATION_FIELD_CONTEXT_ID: CUpti_ActivitySynchronizationFieldIds = 5;
pub const SYNCHRONIZATION_FIELD_STREAM_ID: CUpti_ActivitySynchronizationFieldIds = 6;
pub const SYNCHRONIZATION_FIELD_CUDA_EVENT_ID: CUpti_ActivitySynchronizationFieldIds = 7;
pub const SYNCHRONIZATION_FIELD_CUDA_EVENT_SYNC_ID: CUpti_ActivitySynchronizationFieldIds = 8;
pub const SYNCHRONIZATION_FIELD_RETURN_VALUE: CUpti_ActivitySynchronizationFieldIds = 9;
pub const SYNCHRONIZATION_FIELD_MAX: CUpti_ActivitySynchronizationFieldIds = 10;
pub type CUpti_ActivitySynchronizationFieldIds = ::std::os::raw::c_int;
#[repr(C)]
#[repr(align(8))]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_ActivityInstructionCorrelation {
    pub kind: CUpti_ActivityKind,
    pub flags: CUpti_ActivityFlag,
    pub sourceLocatorId: u32,
    pub functionId: u32,
    pub pcOffset: u32,
    pub pad: u32,
}
impl Default for CUpti_ActivityInstructionCorrelation {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
pub const CUPTI_OPENACC_EVENT_KIND_INVALID: CUpti_OpenAccEventKind = 0;
pub const CUPTI_OPENACC_EVENT_KIND_DEVICE_INIT: CUpti_OpenAccEventKind = 1;
pub const CUPTI_OPENACC_EVENT_KIND_DEVICE_SHUTDOWN: CUpti_OpenAccEventKind = 2;
pub const CUPTI_OPENACC_EVENT_KIND_RUNTIME_SHUTDOWN: CUpti_OpenAccEventKind = 3;
pub const CUPTI_OPENACC_EVENT_KIND_ENQUEUE_LAUNCH: CUpti_OpenAccEventKind = 4;
pub const CUPTI_OPENACC_EVENT_KIND_ENQUEUE_UPLOAD: CUpti_OpenAccEventKind = 5;
pub const CUPTI_OPENACC_EVENT_KIND_ENQUEUE_DOWNLOAD: CUpti_OpenAccEventKind = 6;
pub const CUPTI_OPENACC_EVENT_KIND_WAIT: CUpti_OpenAccEventKind = 7;
pub const CUPTI_OPENACC_EVENT_KIND_IMPLICIT_WAIT: CUpti_OpenAccEventKind = 8;
pub const CUPTI_OPENACC_EVENT_KIND_COMPUTE_CONSTRUCT: CUpti_OpenAccEventKind = 9;
pub const CUPTI_OPENACC_EVENT_KIND_UPDATE: CUpti_OpenAccEventKind = 10;
pub const CUPTI_OPENACC_EVENT_KIND_ENTER_DATA: CUpti_OpenAccEventKind = 11;
pub const CUPTI_OPENACC_EVENT_KIND_EXIT_DATA: CUpti_OpenAccEventKind = 12;
pub const CUPTI_OPENACC_EVENT_KIND_CREATE: CUpti_OpenAccEventKind = 13;
pub const CUPTI_OPENACC_EVENT_KIND_DELETE: CUpti_OpenAccEventKind = 14;
pub const CUPTI_OPENACC_EVENT_KIND_ALLOC: CUpti_OpenAccEventKind = 15;
pub const CUPTI_OPENACC_EVENT_KIND_FREE: CUpti_OpenAccEventKind = 16;
pub const CUPTI_OPENACC_EVENT_KIND_FORCE_INT: CUpti_OpenAccEventKind = 2147483647;
pub type CUpti_OpenAccEventKind = ::std::os::raw::c_int;
pub const CUPTI_OPENACC_CONSTRUCT_KIND_UNKNOWN: CUpti_OpenAccConstructKind = 0;
pub const CUPTI_OPENACC_CONSTRUCT_KIND_PARALLEL: CUpti_OpenAccConstructKind = 1;
pub const CUPTI_OPENACC_CONSTRUCT_KIND_KERNELS: CUpti_OpenAccConstructKind = 2;
pub const CUPTI_OPENACC_CONSTRUCT_KIND_LOOP: CUpti_OpenAccConstructKind = 3;
pub const CUPTI_OPENACC_CONSTRUCT_KIND_DATA: CUpti_OpenAccConstructKind = 4;
pub const CUPTI_OPENACC_CONSTRUCT_KIND_ENTER_DATA: CUpti_OpenAccConstructKind = 5;
pub const CUPTI_OPENACC_CONSTRUCT_KIND_EXIT_DATA: CUpti_OpenAccConstructKind = 6;
pub const CUPTI_OPENACC_CONSTRUCT_KIND_HOST_DATA: CUpti_OpenAccConstructKind = 7;
pub const CUPTI_OPENACC_CONSTRUCT_KIND_ATOMIC: CUpti_OpenAccConstructKind = 8;
pub const CUPTI_OPENACC_CONSTRUCT_KIND_DECLARE: CUpti_OpenAccConstructKind = 9;
pub const CUPTI_OPENACC_CONSTRUCT_KIND_INIT: CUpti_OpenAccConstructKind = 10;
pub const CUPTI_OPENACC_CONSTRUCT_KIND_SHUTDOWN: CUpti_OpenAccConstructKind = 11;
pub const CUPTI_OPENACC_CONSTRUCT_KIND_SET: CUpti_OpenAccConstructKind = 12;
pub const CUPTI_OPENACC_CONSTRUCT_KIND_UPDATE: CUpti_OpenAccConstructKind = 13;
pub const CUPTI_OPENACC_CONSTRUCT_KIND_ROUTINE: CUpti_OpenAccConstructKind = 14;
pub const CUPTI_OPENACC_CONSTRUCT_KIND_WAIT: CUpti_OpenAccConstructKind = 15;
pub const CUPTI_OPENACC_CONSTRUCT_KIND_RUNTIME_API: CUpti_OpenAccConstructKind = 16;
pub const CUPTI_OPENACC_CONSTRUCT_KIND_FORCE_INT: CUpti_OpenAccConstructKind = 2147483647;
pub type CUpti_OpenAccConstructKind = ::std::os::raw::c_int;
pub const CUPTI_OPENMP_EVENT_KIND_INVALID: CUpti_OpenMpEventKind = 0;
pub const CUPTI_OPENMP_EVENT_KIND_PARALLEL: CUpti_OpenMpEventKind = 1;
pub const CUPTI_OPENMP_EVENT_KIND_TASK: CUpti_OpenMpEventKind = 2;
pub const CUPTI_OPENMP_EVENT_KIND_THREAD: CUpti_OpenMpEventKind = 3;
pub const CUPTI_OPENMP_EVENT_KIND_IDLE: CUpti_OpenMpEventKind = 4;
pub const CUPTI_OPENMP_EVENT_KIND_WAIT_BARRIER: CUpti_OpenMpEventKind = 5;
pub const CUPTI_OPENMP_EVENT_KIND_WAIT_TASKWAIT: CUpti_OpenMpEventKind = 6;
pub const CUPTI_OPENMP_EVENT_KIND_FORCE_INT: CUpti_OpenMpEventKind = 2147483647;
pub type CUpti_OpenMpEventKind = ::std::os::raw::c_int;
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_ActivityOpenAcc {
    pub kind: CUpti_ActivityKind,
    pub eventKind: CUpti_OpenAccEventKind,
    pub parentConstruct: CUpti_OpenAccConstructKind,
    pub version: u32,
    pub implicit: u32,
    pub deviceType: u32,
    pub deviceNumber: u32,
    pub threadId: u32,
    pub async_: u64,
    pub asyncMap: u64,
    pub lineNo: u32,
    pub endLineNo: u32,
    pub funcLineNo: u32,
    pub funcEndLineNo: u32,
    pub start: u64,
    pub end: u64,
    pub cuDeviceId: u32,
    pub cuContextId: u32,
    pub cuStreamId: u32,
    pub cuProcessId: u32,
    pub cuThreadId: u32,
    pub externalId: u32,
    pub srcFile: *const ::std::os::raw::c_char,
    pub funcName: *const ::std::os::raw::c_char,
}
impl Default for CUpti_ActivityOpenAcc {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_ActivityOpenAccData {
    pub kind: CUpti_ActivityKind,
    pub eventKind: CUpti_OpenAccEventKind,
    pub parentConstruct: CUpti_OpenAccConstructKind,
    pub version: u32,
    pub implicit: u32,
    pub deviceType: u32,
    pub deviceNumber: u32,
    pub threadId: u32,
    pub async_: u64,
    pub asyncMap: u64,
    pub lineNo: u32,
    pub endLineNo: u32,
    pub funcLineNo: u32,
    pub funcEndLineNo: u32,
    pub start: u64,
    pub end: u64,
    pub cuDeviceId: u32,
    pub cuContextId: u32,
    pub cuStreamId: u32,
    pub cuProcessId: u32,
    pub cuThreadId: u32,
    pub externalId: u32,
    pub srcFile: *const ::std::os::raw::c_char,
    pub funcName: *const ::std::os::raw::c_char,
    pub bytes: u64,
    pub hostPtr: u64,
    pub devicePtr: u64,
    pub varName: *const ::std::os::raw::c_char,
}
impl Default for CUpti_ActivityOpenAccData {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
pub const OPENACC_DATA_FIELD_KIND: CUpti_ActivityOpenAccDataFieldIds = 0;
pub const OPENACC_DATA_FIELD_EVENT_KIND: CUpti_ActivityOpenAccDataFieldIds = 1;
pub const OPENACC_DATA_FIELD_PARENT_CONSTRUCT: CUpti_ActivityOpenAccDataFieldIds = 2;
pub const OPENACC_DATA_FIELD_VERSION: CUpti_ActivityOpenAccDataFieldIds = 3;
pub const OPENACC_DATA_FIELD_IMPLICIT: CUpti_ActivityOpenAccDataFieldIds = 4;
pub const OPENACC_DATA_FIELD_DEVICE_TYPE: CUpti_ActivityOpenAccDataFieldIds = 5;
pub const OPENACC_DATA_FIELD_DEVICE_NUMBER: CUpti_ActivityOpenAccDataFieldIds = 6;
pub const OPENACC_DATA_FIELD_THREAD_ID: CUpti_ActivityOpenAccDataFieldIds = 7;
pub const OPENACC_DATA_FIELD_ASYNC: CUpti_ActivityOpenAccDataFieldIds = 8;
pub const OPENACC_DATA_FIELD_ASYNC_MAP: CUpti_ActivityOpenAccDataFieldIds = 9;
pub const OPENACC_DATA_FIELD_LINE_NO: CUpti_ActivityOpenAccDataFieldIds = 10;
pub const OPENACC_DATA_FIELD_END_LINE_NO: CUpti_ActivityOpenAccDataFieldIds = 11;
pub const OPENACC_DATA_FIELD_FUNC_LINE_NO: CUpti_ActivityOpenAccDataFieldIds = 12;
pub const OPENACC_DATA_FIELD_FUNC_END_LINE_NO: CUpti_ActivityOpenAccDataFieldIds = 13;
pub const OPENACC_DATA_FIELD_START: CUpti_ActivityOpenAccDataFieldIds = 14;
pub const OPENACC_DATA_FIELD_END: CUpti_ActivityOpenAccDataFieldIds = 15;
pub const OPENACC_DATA_FIELD_CU_DEVICE_ID: CUpti_ActivityOpenAccDataFieldIds = 16;
pub const OPENACC_DATA_FIELD_CU_CONTEXT_ID: CUpti_ActivityOpenAccDataFieldIds = 17;
pub const OPENACC_DATA_FIELD_CU_STREAM_ID: CUpti_ActivityOpenAccDataFieldIds = 18;
pub const OPENACC_DATA_FIELD_CU_PROCESS_ID: CUpti_ActivityOpenAccDataFieldIds = 19;
pub const OPENACC_DATA_FIELD_CU_THREAD_ID: CUpti_ActivityOpenAccDataFieldIds = 20;
pub const OPENACC_DATA_FIELD_EXTERNAL_ID: CUpti_ActivityOpenAccDataFieldIds = 21;
pub const OPENACC_DATA_FIELD_SRC_FILE: CUpti_ActivityOpenAccDataFieldIds = 22;
pub const OPENACC_DATA_FIELD_FUNC_NAME: CUpti_ActivityOpenAccDataFieldIds = 23;
pub const OPENACC_DATA_FIELD_BYTES: CUpti_ActivityOpenAccDataFieldIds = 24;
pub const OPENACC_DATA_FIELD_HOST_PTR: CUpti_ActivityOpenAccDataFieldIds = 25;
pub const OPENACC_DATA_FIELD_DEVICE_PTR: CUpti_ActivityOpenAccDataFieldIds = 26;
pub const OPENACC_DATA_FIELD_VAR_NAME: CUpti_ActivityOpenAccDataFieldIds = 27;
pub const OPENACC_DATA_FIELD_MAX: CUpti_ActivityOpenAccDataFieldIds = 28;
pub type CUpti_ActivityOpenAccDataFieldIds = ::std::os::raw::c_int;
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_ActivityOpenAccLaunch {
    pub kind: CUpti_ActivityKind,
    pub eventKind: CUpti_OpenAccEventKind,
    pub parentConstruct: CUpti_OpenAccConstructKind,
    pub version: u32,
    pub implicit: u32,
    pub deviceType: u32,
    pub deviceNumber: u32,
    pub threadId: u32,
    pub async_: u64,
    pub asyncMap: u64,
    pub lineNo: u32,
    pub endLineNo: u32,
    pub funcLineNo: u32,
    pub funcEndLineNo: u32,
    pub start: u64,
    pub end: u64,
    pub cuDeviceId: u32,
    pub cuContextId: u32,
    pub cuStreamId: u32,
    pub cuProcessId: u32,
    pub cuThreadId: u32,
    pub externalId: u32,
    pub srcFile: *const ::std::os::raw::c_char,
    pub funcName: *const ::std::os::raw::c_char,
    pub numGangs: u64,
    pub numWorkers: u64,
    pub vectorLength: u64,
    pub kernelName: *const ::std::os::raw::c_char,
}
impl Default for CUpti_ActivityOpenAccLaunch {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
pub const OPENACC_LAUNCH_FIELD_KIND: CUpti_ActivityOpenAccLaunchFieldIds = 0;
pub const OPENACC_LAUNCH_FIELD_EVENT_KIND: CUpti_ActivityOpenAccLaunchFieldIds = 1;
pub const OPENACC_LAUNCH_FIELD_PARENT_CONSTRUCT: CUpti_ActivityOpenAccLaunchFieldIds = 2;
pub const OPENACC_LAUNCH_FIELD_VERSION: CUpti_ActivityOpenAccLaunchFieldIds = 3;
pub const OPENACC_LAUNCH_FIELD_IMPLICIT: CUpti_ActivityOpenAccLaunchFieldIds = 4;
pub const OPENACC_LAUNCH_FIELD_DEVICE_TYPE: CUpti_ActivityOpenAccLaunchFieldIds = 5;
pub const OPENACC_LAUNCH_FIELD_DEVICE_NUMBER: CUpti_ActivityOpenAccLaunchFieldIds = 6;
pub const OPENACC_LAUNCH_FIELD_THREAD_ID: CUpti_ActivityOpenAccLaunchFieldIds = 7;
pub const OPENACC_LAUNCH_FIELD_ASYNC: CUpti_ActivityOpenAccLaunchFieldIds = 8;
pub const OPENACC_LAUNCH_FIELD_ASYNC_MAP: CUpti_ActivityOpenAccLaunchFieldIds = 9;
pub const OPENACC_LAUNCH_FIELD_LINE_NO: CUpti_ActivityOpenAccLaunchFieldIds = 10;
pub const OPENACC_LAUNCH_FIELD_END_LINE_NO: CUpti_ActivityOpenAccLaunchFieldIds = 11;
pub const OPENACC_LAUNCH_FIELD_FUNC_LINE_NO: CUpti_ActivityOpenAccLaunchFieldIds = 12;
pub const OPENACC_LAUNCH_FIELD_FUNC_END_LINE_NO: CUpti_ActivityOpenAccLaunchFieldIds = 13;
pub const OPENACC_LAUNCH_FIELD_START: CUpti_ActivityOpenAccLaunchFieldIds = 14;
pub const OPENACC_LAUNCH_FIELD_END: CUpti_ActivityOpenAccLaunchFieldIds = 15;
pub const OPENACC_LAUNCH_FIELD_CU_DEVICE_ID: CUpti_ActivityOpenAccLaunchFieldIds = 16;
pub const OPENACC_LAUNCH_FIELD_CU_CONTEXT_ID: CUpti_ActivityOpenAccLaunchFieldIds = 17;
pub const OPENACC_LAUNCH_FIELD_CU_STREAM_ID: CUpti_ActivityOpenAccLaunchFieldIds = 18;
pub const OPENACC_LAUNCH_FIELD_CU_PROCESS_ID: CUpti_ActivityOpenAccLaunchFieldIds = 19;
pub const OPENACC_LAUNCH_FIELD_CU_THREAD_ID: CUpti_ActivityOpenAccLaunchFieldIds = 20;
pub const OPENACC_LAUNCH_FIELD_EXTERNAL_ID: CUpti_ActivityOpenAccLaunchFieldIds = 21;
pub const OPENACC_LAUNCH_FIELD_SRC_FILE: CUpti_ActivityOpenAccLaunchFieldIds = 22;
pub const OPENACC_LAUNCH_FIELD_FUNC_NAME: CUpti_ActivityOpenAccLaunchFieldIds = 23;
pub const OPENACC_LAUNCH_FIELD_NUM_GANGS: CUpti_ActivityOpenAccLaunchFieldIds = 24;
pub const OPENACC_LAUNCH_FIELD_NUM_WORKERS: CUpti_ActivityOpenAccLaunchFieldIds = 25;
pub const OPENACC_LAUNCH_FIELD_VECTOR_LENGTH: CUpti_ActivityOpenAccLaunchFieldIds = 26;
pub const OPENACC_LAUNCH_FIELD_KERNEL_NAME: CUpti_ActivityOpenAccLaunchFieldIds = 27;
pub const OPENACC_LAUNCH_FIELD_MAX: CUpti_ActivityOpenAccLaunchFieldIds = 28;
pub type CUpti_ActivityOpenAccLaunchFieldIds = ::std::os::raw::c_int;
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_ActivityOpenAccOther {
    pub kind: CUpti_ActivityKind,
    pub eventKind: CUpti_OpenAccEventKind,
    pub parentConstruct: CUpti_OpenAccConstructKind,
    pub version: u32,
    pub implicit: u32,
    pub deviceType: u32,
    pub deviceNumber: u32,
    pub threadId: u32,
    pub async_: u64,
    pub asyncMap: u64,
    pub lineNo: u32,
    pub endLineNo: u32,
    pub funcLineNo: u32,
    pub funcEndLineNo: u32,
    pub start: u64,
    pub end: u64,
    pub cuDeviceId: u32,
    pub cuContextId: u32,
    pub cuStreamId: u32,
    pub cuProcessId: u32,
    pub cuThreadId: u32,
    pub externalId: u32,
    pub srcFile: *const ::std::os::raw::c_char,
    pub funcName: *const ::std::os::raw::c_char,
}
impl Default for CUpti_ActivityOpenAccOther {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
pub const OPENACC_OTHER_FIELD_KIND: CUpti_ActivityOpenAccOtherFieldIds = 0;
pub const OPENACC_OTHER_FIELD_EVENT_KIND: CUpti_ActivityOpenAccOtherFieldIds = 1;
pub const OPENACC_OTHER_FIELD_PARENT_CONSTRUCT: CUpti_ActivityOpenAccOtherFieldIds = 2;
pub const OPENACC_OTHER_FIELD_VERSION: CUpti_ActivityOpenAccOtherFieldIds = 3;
pub const OPENACC_OTHER_FIELD_IMPLICIT: CUpti_ActivityOpenAccOtherFieldIds = 4;
pub const OPENACC_OTHER_FIELD_DEVICE_TYPE: CUpti_ActivityOpenAccOtherFieldIds = 5;
pub const OPENACC_OTHER_FIELD_DEVICE_NUMBER: CUpti_ActivityOpenAccOtherFieldIds = 6;
pub const OPENACC_OTHER_FIELD_THREAD_ID: CUpti_ActivityOpenAccOtherFieldIds = 7;
pub const OPENACC_OTHER_FIELD_ASYNC: CUpti_ActivityOpenAccOtherFieldIds = 8;
pub const OPENACC_OTHER_FIELD_ASYNC_MAP: CUpti_ActivityOpenAccOtherFieldIds = 9;
pub const OPENACC_OTHER_FIELD_LINE_NO: CUpti_ActivityOpenAccOtherFieldIds = 10;
pub const OPENACC_OTHER_FIELD_END_LINE_NO: CUpti_ActivityOpenAccOtherFieldIds = 11;
pub const OPENACC_OTHER_FIELD_FUNC_LINE_NO: CUpti_ActivityOpenAccOtherFieldIds = 12;
pub const OPENACC_OTHER_FIELD_FUNC_END_LINE_NO: CUpti_ActivityOpenAccOtherFieldIds = 13;
pub const OPENACC_OTHER_FIELD_START: CUpti_ActivityOpenAccOtherFieldIds = 14;
pub const OPENACC_OTHER_FIELD_END: CUpti_ActivityOpenAccOtherFieldIds = 15;
pub const OPENACC_OTHER_FIELD_CU_DEVICE_ID: CUpti_ActivityOpenAccOtherFieldIds = 16;
pub const OPENACC_OTHER_FIELD_CU_CONTEXT_ID: CUpti_ActivityOpenAccOtherFieldIds = 17;
pub const OPENACC_OTHER_FIELD_CU_STREAM_ID: CUpti_ActivityOpenAccOtherFieldIds = 18;
pub const OPENACC_OTHER_FIELD_CU_PROCESS_ID: CUpti_ActivityOpenAccOtherFieldIds = 19;
pub const OPENACC_OTHER_FIELD_CU_THREAD_ID: CUpti_ActivityOpenAccOtherFieldIds = 20;
pub const OPENACC_OTHER_FIELD_EXTERNAL_ID: CUpti_ActivityOpenAccOtherFieldIds = 21;
pub const OPENACC_OTHER_FIELD_SRC_FILE: CUpti_ActivityOpenAccOtherFieldIds = 22;
pub const OPENACC_OTHER_FIELD_FUNC_NAME: CUpti_ActivityOpenAccOtherFieldIds = 23;
pub const OPENACC_OTHER_FIELD_MAX: CUpti_ActivityOpenAccOtherFieldIds = 24;
pub type CUpti_ActivityOpenAccOtherFieldIds = ::std::os::raw::c_int;
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_ActivityOpenMp {
    pub kind: CUpti_ActivityKind,
    pub eventKind: CUpti_OpenMpEventKind,
    pub version: u32,
    pub threadId: u32,
    pub start: u64,
    pub end: u64,
    pub cuProcessId: u32,
    pub cuThreadId: u32,
}
impl Default for CUpti_ActivityOpenMp {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
pub const OPENMP_FIELD_KIND: CUpti_ActivityOpenMpFieldIds = 0;
pub const OPENMP_FIELD_EVENT_KIND: CUpti_ActivityOpenMpFieldIds = 1;
pub const OPENMP_FIELD_START: CUpti_ActivityOpenMpFieldIds = 2;
pub const OPENMP_FIELD_END: CUpti_ActivityOpenMpFieldIds = 3;
pub const OPENMP_FIELD_CU_THREAD_ID: CUpti_ActivityOpenMpFieldIds = 4;
pub const OPENMP_FIELD_CU_PROCESS_ID: CUpti_ActivityOpenMpFieldIds = 5;
pub const OPENMP_FIELD_MAX: CUpti_ActivityOpenMpFieldIds = 6;
pub type CUpti_ActivityOpenMpFieldIds = ::std::os::raw::c_int;
pub const CUPTI_EXTERNAL_CORRELATION_KIND_INVALID: CUpti_ExternalCorrelationKind = 0;
pub const CUPTI_EXTERNAL_CORRELATION_KIND_UNKNOWN: CUpti_ExternalCorrelationKind = 1;
pub const CUPTI_EXTERNAL_CORRELATION_KIND_OPENACC: CUpti_ExternalCorrelationKind = 2;
pub const CUPTI_EXTERNAL_CORRELATION_KIND_CUSTOM0: CUpti_ExternalCorrelationKind = 3;
pub const CUPTI_EXTERNAL_CORRELATION_KIND_CUSTOM1: CUpti_ExternalCorrelationKind = 4;
pub const CUPTI_EXTERNAL_CORRELATION_KIND_CUSTOM2: CUpti_ExternalCorrelationKind = 5;
pub const CUPTI_EXTERNAL_CORRELATION_KIND_SIZE: CUpti_ExternalCorrelationKind = 6;
pub const CUPTI_EXTERNAL_CORRELATION_KIND_FORCE_INT: CUpti_ExternalCorrelationKind = 2147483647;
pub type CUpti_ExternalCorrelationKind = ::std::os::raw::c_int;
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_ActivityExternalCorrelation {
    pub kind: CUpti_ActivityKind,
    pub externalKind: CUpti_ExternalCorrelationKind,
    pub externalId: u64,
    pub correlationId: u32,
    pub reserved: u32,
}
impl Default for CUpti_ActivityExternalCorrelation {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
pub const EXTERNAL_CORRELATION_FIELD_KIND: CUpti_ActivityExternalCorrelationFieldIds = 0;
pub const EXTERNAL_CORRELATION_FIELD_EXTERNAL_KIND: CUpti_ActivityExternalCorrelationFieldIds = 1;
pub const EXTERNAL_CORRELATION_FIELD_EXTERNAL_ID: CUpti_ActivityExternalCorrelationFieldIds = 2;
pub const EXTERNAL_CORRELATION_FIELD_CORRELATION_ID: CUpti_ActivityExternalCorrelationFieldIds = 3;
pub const EXTERNAL_CORRELATION_FIELD_MAX: CUpti_ActivityExternalCorrelationFieldIds = 4;
pub type CUpti_ActivityExternalCorrelationFieldIds = ::std::os::raw::c_int;
pub const CUPTI_DEV_TYPE_INVALID: CUpti_DevType = 0;
pub const CUPTI_DEV_TYPE_GPU: CUpti_DevType = 1;
pub const CUPTI_DEV_TYPE_NPU: CUpti_DevType = 2;
pub const CUPTI_DEV_TYPE_FORCE_INT: CUpti_DevType = 2147483647;
pub type CUpti_DevType = ::std::os::raw::c_int;
#[repr(C, packed)]
#[derive(Debug, Default, Copy, Clone)]
pub struct CUpti_ActivityNvLinkNpu {
    pub index: u32,
    pub domainId: u32,
}
#[repr(C)]
#[derive(Copy, Clone)]
pub struct CUpti_ActivityNvLink5 {
    pub kind: CUpti_ActivityKind,
    pub nvlinkVersion: u32,
    pub typeDev0: CUpti_DevType,
    pub typeDev1: CUpti_DevType,
    pub idDev0: CUpti_ActivityNvLink5__bindgen_ty_1,
    pub idDev1: CUpti_ActivityNvLink5__bindgen_ty_2,
    pub flag: u32,
    pub physicalNvLinkCount: u32,
    pub portDev0: *mut u32,
    pub portDev1: *mut u32,
    pub bandwidth: u64,
    pub nvswitchConnected: u8,
    pub pad: [u8; 7usize],
}
#[repr(C)]
#[derive(Copy, Clone)]
pub union CUpti_ActivityNvLink5__bindgen_ty_1 {
    pub uuidDev: CUuuid,
    pub npu: CUpti_ActivityNvLinkNpu,
}
impl Default for CUpti_ActivityNvLink5__bindgen_ty_1 {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
#[repr(C)]
#[derive(Copy, Clone)]
pub union CUpti_ActivityNvLink5__bindgen_ty_2 {
    pub uuidDev: CUuuid,
    pub npu: CUpti_ActivityNvLinkNpu,
}
impl Default for CUpti_ActivityNvLink5__bindgen_ty_2 {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
impl Default for CUpti_ActivityNvLink5 {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
pub const NVLINK_FIELD_KIND: CUpti_ActivityNvLinkFieldIds = 0;
pub const NVLINK_FIELD_NVLINK_VERSION: CUpti_ActivityNvLinkFieldIds = 1;
pub const NVLINK_FIELD_TYPE_DEV0: CUpti_ActivityNvLinkFieldIds = 2;
pub const NVLINK_FIELD_TYPE_DEV1: CUpti_ActivityNvLinkFieldIds = 3;
pub const NVLINK_FIELD_ID_DEV0: CUpti_ActivityNvLinkFieldIds = 4;
pub const NVLINK_FIELD_ID_DEV1: CUpti_ActivityNvLinkFieldIds = 5;
pub const NVLINK_FIELD_FLAG: CUpti_ActivityNvLinkFieldIds = 6;
pub const NVLINK_FIELD_PHYSICAL_NVLINK_COUNT: CUpti_ActivityNvLinkFieldIds = 7;
pub const NVLINK_FIELD_PORT_DEV0: CUpti_ActivityNvLinkFieldIds = 8;
pub const NVLINK_FIELD_PORT_DEV1: CUpti_ActivityNvLinkFieldIds = 9;
pub const NVLINK_FIELD_BANDWIDTH: CUpti_ActivityNvLinkFieldIds = 10;
pub const NVLINK_FIELD_NVSWITCH_CONNECTED: CUpti_ActivityNvLinkFieldIds = 11;
pub const NVLINK_FIELD_MAX: CUpti_ActivityNvLinkFieldIds = 12;
pub type CUpti_ActivityNvLinkFieldIds = ::std::os::raw::c_int;
pub const CUPTI_PCIE_DEVICE_TYPE_GPU: CUpti_PcieDeviceType = 0;
pub const CUPTI_PCIE_DEVICE_TYPE_BRIDGE: CUpti_PcieDeviceType = 1;
pub const CUPTI_PCIE_DEVICE_TYPE_FORCE_INT: CUpti_PcieDeviceType = 2147483647;
pub type CUpti_PcieDeviceType = ::std::os::raw::c_int;
#[repr(C, packed)]
#[derive(Debug, Default, Copy, Clone)]
pub struct CUpti_ActivityPcieGpuAttr {
    pub uuidDev: CUuuid,
    pub peerDev: [CUdevice; 32usize],
}
#[repr(C, packed)]
#[derive(Debug, Default, Copy, Clone)]
pub struct CUpti_ActivityPcieBridgeAttr {
    pub secondaryBus: u16,
    pub deviceId: u16,
    pub vendorId: u16,
    pub pad0: u16,
}
#[repr(C)]
#[repr(align(8))]
#[derive(Copy, Clone)]
pub struct CUpti_ActivityPcie {
    pub kind: CUpti_ActivityKind,
    pub type_: CUpti_PcieDeviceType,
    pub id: CUpti_ActivityPcie__bindgen_ty_1,
    pub domain: u32,
    pub pcieGeneration: u16,
    pub linkRate: u16,
    pub linkWidth: u16,
    pub upstreamBus: u16,
    pub attr: CUpti_ActivityPcie__bindgen_ty_2,
}
#[repr(C, packed)]
#[derive(Copy, Clone)]
pub union CUpti_ActivityPcie__bindgen_ty_1 {
    pub devId: CUdevice,
    pub bridgeId: u32,
}
impl Default for CUpti_ActivityPcie__bindgen_ty_1 {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
#[repr(C)]
#[derive(Copy, Clone)]
pub union CUpti_ActivityPcie__bindgen_ty_2 {
    pub gpuAttr: CUpti_ActivityPcieGpuAttr,
    pub bridgeAttr: CUpti_ActivityPcieBridgeAttr,
}
impl Default for CUpti_ActivityPcie__bindgen_ty_2 {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
impl Default for CUpti_ActivityPcie {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
pub const PCIE_FIELD_KIND: CUpti_ActivityPcieFieldIds = 0;
pub const PCIE_FIELD_TYPE: CUpti_ActivityPcieFieldIds = 1;
pub const PCIE_FIELD_ID: CUpti_ActivityPcieFieldIds = 2;
pub const PCIE_FIELD_DOMAIN: CUpti_ActivityPcieFieldIds = 3;
pub const PCIE_FIELD_PCIE_GENERATION: CUpti_ActivityPcieFieldIds = 4;
pub const PCIE_FIELD_LINK_RATE: CUpti_ActivityPcieFieldIds = 5;
pub const PCIE_FIELD_LINK_WIDTH: CUpti_ActivityPcieFieldIds = 6;
pub const PCIE_FIELD_UPSTREAM_BUS: CUpti_ActivityPcieFieldIds = 7;
pub const PCIE_FIELD_ATTR: CUpti_ActivityPcieFieldIds = 8;
pub const PCIE_FIELD_MAX: CUpti_ActivityPcieFieldIds = 9;
pub type CUpti_ActivityPcieFieldIds = ::std::os::raw::c_int;
pub const CUPTI_PCIE_GEN_GEN1: CUpti_PcieGen = 1;
pub const CUPTI_PCIE_GEN_GEN2: CUpti_PcieGen = 2;
pub const CUPTI_PCIE_GEN_GEN3: CUpti_PcieGen = 3;
pub const CUPTI_PCIE_GEN_GEN4: CUpti_PcieGen = 4;
pub const CUPTI_PCIE_GEN_GEN5: CUpti_PcieGen = 5;
pub const CUPTI_PCIE_GEN_GEN6: CUpti_PcieGen = 6;
pub const CUPTI_PCIE_GEN_FORCE_INT: CUpti_PcieGen = 2147483647;
pub type CUpti_PcieGen = ::std::os::raw::c_int;
pub const CUPTI_CONFIDENTIAL_COMPUTE_INVALID_ROTATION_EVENT:
    CUpti_ConfidentialComputeRotationEventType = 0;
pub const CUPTI_CONFIDENTIAL_COMPUTE_KEY_ROTATION_CHANNEL_BLOCKED:
    CUpti_ConfidentialComputeRotationEventType = 1;
pub const CUPTI_CONFIDENTIAL_COMPUTE_KEY_ROTATION_CHANNEL_DRAINED:
    CUpti_ConfidentialComputeRotationEventType = 2;
pub const CUPTI_CONFIDENTIAL_COMPUTE_KEY_ROTATION_CHANNEL_UNBLOCKED:
    CUpti_ConfidentialComputeRotationEventType = 3;
pub const CUPTI_CONFIDENTIAL_COMPUTE_EVENT_TYPE_FORCE_INT:
    CUpti_ConfidentialComputeRotationEventType = 2147483647;
pub type CUpti_ConfidentialComputeRotationEventType = ::std::os::raw::c_int;
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_ActivityConfidentialComputeRotation {
    pub kind: CUpti_ActivityKind,
    pub eventType: CUpti_ConfidentialComputeRotationEventType,
    pub deviceId: u32,
    pub contextId: u32,
    pub channelId: u32,
    pub channelType: CUpti_ChannelType,
    pub timestamp: u64,
}
impl Default for CUpti_ActivityConfidentialComputeRotation {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
pub const CONFIDENTIAL_COMPUTE_ROTATION_FIELD_KIND:
    CUpti_ActivityConfidentialComputeRotationFieldIds = 0;
pub const CONFIDENTIAL_COMPUTE_ROTATION_FIELD_EVENT_TYPE:
    CUpti_ActivityConfidentialComputeRotationFieldIds = 1;
pub const CONFIDENTIAL_COMPUTE_ROTATION_FIELD_DEVICE_ID:
    CUpti_ActivityConfidentialComputeRotationFieldIds = 2;
pub const CONFIDENTIAL_COMPUTE_ROTATION_FIELD_CONTEXT_ID:
    CUpti_ActivityConfidentialComputeRotationFieldIds = 3;
pub const CONFIDENTIAL_COMPUTE_ROTATION_FIELD_CHANNEL_ID:
    CUpti_ActivityConfidentialComputeRotationFieldIds = 4;
pub const CONFIDENTIAL_COMPUTE_ROTATION_FIELD_CHANNEL_TYPE:
    CUpti_ActivityConfidentialComputeRotationFieldIds = 5;
pub const CONFIDENTIAL_COMPUTE_ROTATION_FIELD_TIMESTAMP:
    CUpti_ActivityConfidentialComputeRotationFieldIds = 6;
pub const CONFIDENTIAL_COMPUTE_ROTATION_FIELD_MAX:
    CUpti_ActivityConfidentialComputeRotationFieldIds = 7;
pub type CUpti_ActivityConfidentialComputeRotationFieldIds = ::std::os::raw::c_int;
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_ActivityInstantaneousEvent {
    pub kind: CUpti_ActivityKind,
    pub id: CUpti_EventID,
    pub value: u64,
    pub timestamp: u64,
    pub deviceId: u32,
    pub reserved: u32,
}
impl Default for CUpti_ActivityInstantaneousEvent {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_ActivityInstantaneousEventInstance {
    pub kind: CUpti_ActivityKind,
    pub id: CUpti_EventID,
    pub value: u64,
    pub timestamp: u64,
    pub deviceId: u32,
    pub instance: u8,
    pub pad: [u8; 3usize],
}
impl Default for CUpti_ActivityInstantaneousEventInstance {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
#[repr(C)]
#[derive(Copy, Clone)]
pub struct CUpti_ActivityInstantaneousMetric {
    pub kind: CUpti_ActivityKind,
    pub id: CUpti_MetricID,
    pub value: CUpti_MetricValue,
    pub timestamp: u64,
    pub deviceId: u32,
    pub flags: u8,
    pub pad: [u8; 3usize],
}
impl Default for CUpti_ActivityInstantaneousMetric {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
#[repr(C)]
#[derive(Copy, Clone)]
pub struct CUpti_ActivityInstantaneousMetricInstance {
    pub kind: CUpti_ActivityKind,
    pub id: CUpti_MetricID,
    pub value: CUpti_MetricValue,
    pub timestamp: u64,
    pub deviceId: u32,
    pub flags: u8,
    pub instance: u8,
    pub pad: [u8; 2usize],
}
impl Default for CUpti_ActivityInstantaneousMetricInstance {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
pub const CUPTI_ACTIVITY_JIT_ENTRY_INVALID: CUpti_ActivityJitEntryType = 0;
pub const CUPTI_ACTIVITY_JIT_ENTRY_PTX_TO_CUBIN: CUpti_ActivityJitEntryType = 1;
pub const CUPTI_ACTIVITY_JIT_ENTRY_NVVM_IR_TO_PTX: CUpti_ActivityJitEntryType = 2;
pub const CUPTI_ACTIVITY_JIT_ENTRY_TYPE_FORCE_INT: CUpti_ActivityJitEntryType = 2147483647;
pub type CUpti_ActivityJitEntryType = ::std::os::raw::c_int;
pub const CUPTI_ACTIVITY_JIT_OPERATION_INVALID: CUpti_ActivityJitOperationType = 0;
pub const CUPTI_ACTIVITY_JIT_OPERATION_CACHE_LOAD: CUpti_ActivityJitOperationType = 1;
pub const CUPTI_ACTIVITY_JIT_OPERATION_CACHE_STORE: CUpti_ActivityJitOperationType = 2;
pub const CUPTI_ACTIVITY_JIT_OPERATION_COMPILE: CUpti_ActivityJitOperationType = 3;
pub const CUPTI_ACTIVITY_JIT_OPERATION_TYPE_FORCE_INT: CUpti_ActivityJitOperationType = 2147483647;
pub type CUpti_ActivityJitOperationType = ::std::os::raw::c_int;
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_ActivityJit2 {
    pub kind: CUpti_ActivityKind,
    pub jitEntryType: CUpti_ActivityJitEntryType,
    pub jitOperationType: CUpti_ActivityJitOperationType,
    pub deviceId: u32,
    pub start: u64,
    pub end: u64,
    pub correlationId: u32,
    pub padding: u32,
    pub jitOperationCorrelationId: u64,
    pub cacheSize: u64,
    pub cachePath: *const ::std::os::raw::c_char,
    pub processId: u32,
    pub threadId: u32,
}
impl Default for CUpti_ActivityJit2 {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
pub const JIT_FIELD_KIND: CUpti_ActivityJitFieldIds = 0;
pub const JIT_FIELD_ENTRY_TYPE: CUpti_ActivityJitFieldIds = 1;
pub const JIT_FIELD_OPERATION_TYPE: CUpti_ActivityJitFieldIds = 2;
pub const JIT_FIELD_DEVICE_ID: CUpti_ActivityJitFieldIds = 3;
pub const JIT_FIELD_START: CUpti_ActivityJitFieldIds = 4;
pub const JIT_FIELD_END: CUpti_ActivityJitFieldIds = 5;
pub const JIT_FIELD_CORRELATION_ID: CUpti_ActivityJitFieldIds = 6;
pub const JIT_FIELD_OPERATION_CORRELATION_ID: CUpti_ActivityJitFieldIds = 7;
pub const JIT_FIELD_CACHE_SIZE: CUpti_ActivityJitFieldIds = 8;
pub const JIT_FIELD_CACHE_PATH: CUpti_ActivityJitFieldIds = 9;
pub const JIT_FIELD_PROCESS_ID: CUpti_ActivityJitFieldIds = 10;
pub const JIT_FIELD_THREAD_ID: CUpti_ActivityJitFieldIds = 11;
pub const JIT_FIELD_MAX: CUpti_ActivityJitFieldIds = 12;
pub type CUpti_ActivityJitFieldIds = ::std::os::raw::c_int;
#[repr(C, packed)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_ActivityGraphTrace2 {
    pub kind: CUpti_ActivityKind,
    pub correlationId: u32,
    pub start: u64,
    pub end: u64,
    pub deviceId: u32,
    pub graphId: u32,
    pub contextId: u32,
    pub streamId: u32,
    pub reserved: *mut ::std::os::raw::c_void,
    pub endDeviceId: u32,
    pub endContextId: u32,
}
impl Default for CUpti_ActivityGraphTrace2 {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
pub const GRAPH_TRACE_FIELD_KIND: CUpti_ActivityGraphTraceFieldIds = 0;
pub const GRAPH_TRACE_FIELD_CORRELATION_ID: CUpti_ActivityGraphTraceFieldIds = 1;
pub const GRAPH_TRACE_FIELD_START: CUpti_ActivityGraphTraceFieldIds = 2;
pub const GRAPH_TRACE_FIELD_END: CUpti_ActivityGraphTraceFieldIds = 3;
pub const GRAPH_TRACE_FIELD_DEVICE_ID: CUpti_ActivityGraphTraceFieldIds = 4;
pub const GRAPH_TRACE_FIELD_GRAPH_ID: CUpti_ActivityGraphTraceFieldIds = 5;
pub const GRAPH_TRACE_FIELD_CONTEXT_ID: CUpti_ActivityGraphTraceFieldIds = 6;
pub const GRAPH_TRACE_FIELD_STREAM_ID: CUpti_ActivityGraphTraceFieldIds = 7;
pub const GRAPH_TRACE_FIELD_END_DEVICE_ID: CUpti_ActivityGraphTraceFieldIds = 8;
pub const GRAPH_TRACE_FIELD_END_CONTEXT_ID: CUpti_ActivityGraphTraceFieldIds = 9;
pub const GRAPH_TRACE_FIELD_MAX: CUpti_ActivityGraphTraceFieldIds = 10;
pub type CUpti_ActivityGraphTraceFieldIds = ::std::os::raw::c_int;
pub const CUPTI_DEVICE_GRAPH_LAUNCH_MODE_INVALID: CUpti_DeviceGraphLaunchMode = 0;
pub const CUPTI_DEVICE_GRAPH_LAUNCH_MODE_FIRE_AND_FORGET: CUpti_DeviceGraphLaunchMode = 1;
pub const CUPTI_DEVICE_GRAPH_LAUNCH_MODE_TAIL: CUpti_DeviceGraphLaunchMode = 2;
pub const CUPTI_DEVICE_GRAPH_LAUNCH_MODE_FIRE_AND_FORGET_AS_SIBLING: CUpti_DeviceGraphLaunchMode =
    3;
pub type CUpti_DeviceGraphLaunchMode = ::std::os::raw::c_int;
#[repr(C, packed)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_ActivityDeviceGraphTrace {
    pub kind: CUpti_ActivityKind,
    pub deviceId: u32,
    pub start: u64,
    pub end: u64,
    pub graphId: u32,
    pub launcherGraphId: u32,
    pub deviceLaunchMode: u32,
    pub contextId: u32,
    pub streamId: u64,
    pub reserved: *mut ::std::os::raw::c_void,
}
impl Default for CUpti_ActivityDeviceGraphTrace {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
pub const DEVICE_GRAPH_TRACE_FIELD_KIND: CUpti_ActivityDeviceGraphTraceFieldIds = 0;
pub const DEVICE_GRAPH_TRACE_FIELD_DEVICE_ID: CUpti_ActivityDeviceGraphTraceFieldIds = 1;
pub const DEVICE_GRAPH_TRACE_FIELD_START: CUpti_ActivityDeviceGraphTraceFieldIds = 2;
pub const DEVICE_GRAPH_TRACE_FIELD_END: CUpti_ActivityDeviceGraphTraceFieldIds = 3;
pub const DEVICE_GRAPH_TRACE_FIELD_GRAPH_ID: CUpti_ActivityDeviceGraphTraceFieldIds = 4;
pub const DEVICE_GRAPH_TRACE_FIELD_LAUNCHER_GRAPH_ID: CUpti_ActivityDeviceGraphTraceFieldIds = 5;
pub const DEVICE_GRAPH_TRACE_FIELD_DEVICE_LAUNCH_MODE: CUpti_ActivityDeviceGraphTraceFieldIds = 6;
pub const DEVICE_GRAPH_TRACE_FIELD_CONTEXT_ID: CUpti_ActivityDeviceGraphTraceFieldIds = 7;
pub const DEVICE_GRAPH_TRACE_FIELD_STREAM_ID: CUpti_ActivityDeviceGraphTraceFieldIds = 8;
pub const DEVICE_GRAPH_TRACE_FIELD_MAX: CUpti_ActivityDeviceGraphTraceFieldIds = 9;
pub type CUpti_ActivityDeviceGraphTraceFieldIds = ::std::os::raw::c_int;
#[repr(C, packed)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_ActivityMemDecompress {
    pub kind: CUpti_ActivityKind,
    pub deviceId: u32,
    pub contextId: u32,
    pub streamId: u32,
    pub channelID: u32,
    pub channelType: CUpti_ChannelType,
    pub correlationId: u32,
    pub numberOfOperations: u32,
    pub sourceBytes: u64,
    pub reserved0: *mut ::std::os::raw::c_void,
    pub start: u64,
    pub end: u64,
}
impl Default for CUpti_ActivityMemDecompress {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
pub const MEM_DECOMPRESS_FIELD_KIND: CUpti_ActivityMemDecompressFieldIds = 0;
pub const MEM_DECOMPRESS_FIELD_DEVICE_ID: CUpti_ActivityMemDecompressFieldIds = 1;
pub const MEM_DECOMPRESS_FIELD_CONTEXT_ID: CUpti_ActivityMemDecompressFieldIds = 2;
pub const MEM_DECOMPRESS_FIELD_STREAM_ID: CUpti_ActivityMemDecompressFieldIds = 3;
pub const MEM_DECOMPRESS_FIELD_CHANNEL_ID: CUpti_ActivityMemDecompressFieldIds = 4;
pub const MEM_DECOMPRESS_FIELD_CHANNEL_TYPE: CUpti_ActivityMemDecompressFieldIds = 5;
pub const MEM_DECOMPRESS_FIELD_CORRELATION_ID: CUpti_ActivityMemDecompressFieldIds = 6;
pub const MEM_DECOMPRESS_FIELD_NUMBER_OF_OPERATIONS: CUpti_ActivityMemDecompressFieldIds = 7;
pub const MEM_DECOMPRESS_FIELD_SOURCE_BYTES: CUpti_ActivityMemDecompressFieldIds = 8;
pub const MEM_DECOMPRESS_FIELD_START: CUpti_ActivityMemDecompressFieldIds = 9;
pub const MEM_DECOMPRESS_FIELD_END: CUpti_ActivityMemDecompressFieldIds = 10;
pub const MEM_DECOMPRESS_FIELD_MAX: CUpti_ActivityMemDecompressFieldIds = 11;
pub type CUpti_ActivityMemDecompressFieldIds = ::std::os::raw::c_int;
#[repr(C, packed)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_ActivityGraphHostNode {
    pub kind: CUpti_ActivityKind,
    pub streamId: u32,
    pub contextId: u32,
    pub deviceId: u32,
    pub correlationId: u32,
    pub graphId: u32,
    pub graphNodeId: u64,
    pub processId: u32,
    pub threadId: u32,
    pub start: u64,
    pub end: u64,
}
impl Default for CUpti_ActivityGraphHostNode {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
pub const GRAPH_HOST_NODE_FIELD_KIND: CUpti_ActivityGraphHostNodeFieldIds = 0;
pub const GRAPH_HOST_NODE_FIELD_STREAM_ID: CUpti_ActivityGraphHostNodeFieldIds = 1;
pub const GRAPH_HOST_NODE_FIELD_CONTEXT_ID: CUpti_ActivityGraphHostNodeFieldIds = 2;
pub const GRAPH_HOST_NODE_FIELD_DEVICE_ID: CUpti_ActivityGraphHostNodeFieldIds = 3;
pub const GRAPH_HOST_NODE_FIELD_CORRELATION_ID: CUpti_ActivityGraphHostNodeFieldIds = 4;
pub const GRAPH_HOST_NODE_FIELD_GRAPH_ID: CUpti_ActivityGraphHostNodeFieldIds = 5;
pub const GRAPH_HOST_NODE_FIELD_GRAPH_NODE_ID: CUpti_ActivityGraphHostNodeFieldIds = 6;
pub const GRAPH_HOST_NODE_FIELD_PROCESS_ID: CUpti_ActivityGraphHostNodeFieldIds = 7;
pub const GRAPH_HOST_NODE_FIELD_THREAD_ID: CUpti_ActivityGraphHostNodeFieldIds = 8;
pub const GRAPH_HOST_NODE_FIELD_START: CUpti_ActivityGraphHostNodeFieldIds = 9;
pub const GRAPH_HOST_NODE_FIELD_END: CUpti_ActivityGraphHostNodeFieldIds = 10;
pub const GRAPH_HOST_NODE_FIELD_MAX: CUpti_ActivityGraphHostNodeFieldIds = 11;
pub type CUpti_ActivityGraphHostNodeFieldIds = ::std::os::raw::c_int;
pub const CUPTI_COMPUTE_ENGINE_CTX_SWITCH_OPERATION_INVALID:
    CUpti_ComputeEngineCtxSwitchOperationType = 0;
pub const CUPTI_COMPUTE_ENGINE_CTX_SWITCH_OPERATION_START:
    CUpti_ComputeEngineCtxSwitchOperationType = 1;
pub const CUPTI_COMPUTE_ENGINE_CTX_SWITCH_OPERATION_END: CUpti_ComputeEngineCtxSwitchOperationType =
    2;
pub const CUPTI_COMPUTE_ENGINE_CTX_SWITCH_OPERATION_COUNT:
    CUpti_ComputeEngineCtxSwitchOperationType = 2147483647;
pub type CUpti_ComputeEngineCtxSwitchOperationType = ::std::os::raw::c_int;
#[repr(C, packed)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_ActivityComputeEngineCtxSwitch {
    pub kind: CUpti_ActivityKind,
    pub contextId: u32,
    pub timestamp: u64,
    pub operationType: CUpti_ComputeEngineCtxSwitchOperationType,
    pub padding: u32,
}
impl Default for CUpti_ActivityComputeEngineCtxSwitch {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
pub const COMPUTE_ENGINE_CTX_SWITCH_FIELD_KIND: CUpti_ActivityComputeEngineCtxSwitchFieldIds = 0;
pub const COMPUTE_ENGINE_CTX_SWITCH_FIELD_CONTEXT_ID: CUpti_ActivityComputeEngineCtxSwitchFieldIds =
    1;
pub const COMPUTE_ENGINE_CTX_SWITCH_FIELD_TIMESTAMP: CUpti_ActivityComputeEngineCtxSwitchFieldIds =
    2;
pub const COMPUTE_ENGINE_CTX_SWITCH_FIELD_OPERATION_TYPE:
    CUpti_ActivityComputeEngineCtxSwitchFieldIds = 3;
pub const COMPUTE_ENGINE_CTX_SWITCH_FIELD_MAX: CUpti_ActivityComputeEngineCtxSwitchFieldIds = 4;
pub type CUpti_ActivityComputeEngineCtxSwitchFieldIds = ::std::os::raw::c_int;
#[repr(C, packed)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_ActivityHostLaunch {
    pub kind: CUpti_ActivityKind,
    pub streamId: u32,
    pub contextId: u32,
    pub deviceId: u32,
    pub correlationId: u32,
    pub processId: u32,
    pub threadId: u32,
    pub padding: u32,
    pub start: u64,
    pub end: u64,
}
impl Default for CUpti_ActivityHostLaunch {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
pub const HOST_LAUNCH_FIELD_KIND: CUpti_ActivityHostLaunchFieldIds = 0;
pub const HOST_LAUNCH_FIELD_STREAM_ID: CUpti_ActivityHostLaunchFieldIds = 1;
pub const HOST_LAUNCH_FIELD_CONTEXT_ID: CUpti_ActivityHostLaunchFieldIds = 2;
pub const HOST_LAUNCH_FIELD_DEVICE_ID: CUpti_ActivityHostLaunchFieldIds = 3;
pub const HOST_LAUNCH_FIELD_CORRELATION_ID: CUpti_ActivityHostLaunchFieldIds = 4;
pub const HOST_LAUNCH_FIELD_PROCESS_ID: CUpti_ActivityHostLaunchFieldIds = 5;
pub const HOST_LAUNCH_FIELD_THREAD_ID: CUpti_ActivityHostLaunchFieldIds = 6;
pub const HOST_LAUNCH_FIELD_START: CUpti_ActivityHostLaunchFieldIds = 7;
pub const HOST_LAUNCH_FIELD_END: CUpti_ActivityHostLaunchFieldIds = 8;
pub const HOST_LAUNCH_FIELD_MAX: CUpti_ActivityHostLaunchFieldIds = 9;
pub type CUpti_ActivityHostLaunchFieldIds = ::std::os::raw::c_int;
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_ActivityGreenContext3 {
    pub kind: CUpti_ActivityKind,
    pub contextId: u32,
    pub parentContextId: u32,
    pub deviceId: u32,
    pub numTpcs: u32,
    pub numMultiprocessors: u16,
    pub logicalTpcMaskSize: u8,
    pub padding: u8,
    pub logicalTpcMask: [u32; 32usize],
    pub workqueueResourceId: u64,
    pub workqueueConcurrencyLimit: u32,
    pub workqueueSharingScope: u32,
    pub workqueueChannelCount: u32,
    pub padding2: u32,
    pub workqueueChannelIds: [u32; 32usize],
}
impl Default for CUpti_ActivityGreenContext3 {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
pub const GREEN_CONTEXT_FIELD_KIND: CUpti_ActivityGreenContextFieldIds = 0;
pub const GREEN_CONTEXT_FIELD_CONTEXT_ID: CUpti_ActivityGreenContextFieldIds = 1;
pub const GREEN_CONTEXT_FIELD_PARENT_CONTEXT_ID: CUpti_ActivityGreenContextFieldIds = 2;
pub const GREEN_CONTEXT_FIELD_DEVICE_ID: CUpti_ActivityGreenContextFieldIds = 3;
pub const GREEN_CONTEXT_FIELD_NUM_MULTIPROCESSORS: CUpti_ActivityGreenContextFieldIds = 4;
pub const GREEN_CONTEXT_FIELD_NUM_TPCS: CUpti_ActivityGreenContextFieldIds = 5;
pub const GREEN_CONTEXT_FIELD_LOGICAL_TPC_MASK_SIZE: CUpti_ActivityGreenContextFieldIds = 6;
pub const GREEN_CONTEXT_FIELD_LOGICAL_TPC_MASK: CUpti_ActivityGreenContextFieldIds = 7;
pub const GREEN_CONTEXT_FIELD_WORKQUEUE_RESOURCE_ID: CUpti_ActivityGreenContextFieldIds = 8;
pub const GREEN_CONTEXT_FIELD_WORKQUEUE_CONCURRENCY_LIMIT: CUpti_ActivityGreenContextFieldIds = 9;
pub const GREEN_CONTEXT_FIELD_WORKQUEUE_SHARING_SCOPE: CUpti_ActivityGreenContextFieldIds = 10;
pub const GREEN_CONTEXT_FIELD_WORKQUEUE_CHANNEL_COUNT: CUpti_ActivityGreenContextFieldIds = 11;
pub const GREEN_CONTEXT_FIELD_WORKQUEUE_CHANNEL_IDS: CUpti_ActivityGreenContextFieldIds = 12;
pub const GREEN_CONTEXT_FIELD_MAX: CUpti_ActivityGreenContextFieldIds = 13;
pub type CUpti_ActivityGreenContextFieldIds = ::std::os::raw::c_int;
pub const CUPTI_ACTIVITY_ATTR_DEVICE_BUFFER_SIZE: CUpti_ActivityAttribute = 0;
pub const CUPTI_ACTIVITY_ATTR_DEVICE_BUFFER_SIZE_CDP: CUpti_ActivityAttribute = 1;
pub const CUPTI_ACTIVITY_ATTR_DEVICE_BUFFER_POOL_LIMIT: CUpti_ActivityAttribute = 2;
pub const CUPTI_ACTIVITY_ATTR_PROFILING_SEMAPHORE_POOL_SIZE: CUpti_ActivityAttribute = 3;
pub const CUPTI_ACTIVITY_ATTR_PROFILING_SEMAPHORE_POOL_LIMIT: CUpti_ActivityAttribute = 4;
pub const CUPTI_ACTIVITY_ATTR_ZEROED_OUT_ACTIVITY_BUFFER: CUpti_ActivityAttribute = 5;
pub const CUPTI_ACTIVITY_ATTR_DEVICE_BUFFER_PRE_ALLOCATE_VALUE: CUpti_ActivityAttribute = 6;
pub const CUPTI_ACTIVITY_ATTR_PROFILING_SEMAPHORE_PRE_ALLOCATE_VALUE: CUpti_ActivityAttribute = 7;
pub const CUPTI_ACTIVITY_ATTR_MEM_ALLOCATION_TYPE_HOST_PINNED: CUpti_ActivityAttribute = 8;
pub const CUPTI_ACTIVITY_ATTR_PER_THREAD_ACTIVITY_BUFFER: CUpti_ActivityAttribute = 9;
pub const CUPTI_ACTIVITY_ATTR_DEVICE_BUFFER_SIZE_DEVICE_GRAPHS: CUpti_ActivityAttribute = 10;
pub const CUPTI_ACTIVITY_ATTR_USER_DEFINED_RECORDS: CUpti_ActivityAttribute = 11;
pub const CUPTI_ACTIVITY_ATTR_MULTIPLE_SUBSCRIBER_STATE: CUpti_ActivityAttribute = 12;
pub const CUPTI_ACTIVITY_ATTR_ENABLE_HES: CUpti_ActivityAttribute = 13;
pub const CUPTI_ACTIVITY_ATTR_ENABLE_ALLOCATION_SOURCE_TRACKING: CUpti_ActivityAttribute = 14;
pub const CUPTI_ACTIVITY_ATTR_ENABLE_KERNEL_LATENCY_TIMESTAMPS: CUpti_ActivityAttribute = 15;
pub const CUPTI_ACTIVITY_ATTR_ENABLE_ALL_SYNC_RECORDS: CUpti_ActivityAttribute = 16;
pub const CUPTI_ACTIVITY_ATTR_ENABLE_CUDA_EVENT_DEVICE_TIMESTAMPS: CUpti_ActivityAttribute = 17;
pub const CUPTI_ACTIVITY_ATTR_ENABLE_KERNEL_LAUNCH_ATTRIBUTES: CUpti_ActivityAttribute = 18;
pub const CUPTI_ACTIVITY_ATTR_ENABLE_DEVICE_GRAPH_TRACE: CUpti_ActivityAttribute = 19;
pub const CUPTI_ACTIVITY_ATTR_ENABLE_MULTI_SUBSCRIBER_GRAPH_TRACE: CUpti_ActivityAttribute = 20;
pub const CUPTI_ACTIVITY_ATTR_THREAD_ID_TYPE: CUpti_ActivityAttribute = 21;
pub const CUPTI_ACTIVITY_ATTR_TIMESTAMP_CALLBACK: CUpti_ActivityAttribute = 22;
pub const CUPTI_ACTIVITY_ATTR_ENABLE_CIG_MODE: CUpti_ActivityAttribute = 23;
pub const CUPTI_ACTIVITY_ATTR_COUNT: CUpti_ActivityAttribute = 24;
pub const CUPTI_ACTIVITY_ATTR_DEVICE_BUFFER_FORCE_INT: CUpti_ActivityAttribute = 2147483647;
pub type CUpti_ActivityAttribute = ::std::os::raw::c_int;
pub const CUPTI_ACTIVITY_THREAD_ID_TYPE_DEFAULT: CUpti_ActivityThreadIdType = 0;
pub const CUPTI_ACTIVITY_THREAD_ID_TYPE_SYSTEM: CUpti_ActivityThreadIdType = 1;
pub const CUPTI_ACTIVITY_THREAD_ID_TYPE_SIZE: CUpti_ActivityThreadIdType = 2;
pub const CUPTI_ACTIVITY_THREAD_ID_TYPE_FORCE_INT: CUpti_ActivityThreadIdType = 2147483647;
pub type CUpti_ActivityThreadIdType = ::std::os::raw::c_int;
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_ActivityConfig {
    pub structSize: usize,
    pub fieldSelection: CUpti_ActivityFieldSelection,
    pub pKindOptions: *mut ::std::os::raw::c_void,
}
impl Default for CUpti_ActivityConfig {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
pub type CUpti_BuffersCallbackRequestFunc = ::std::option::Option<
    unsafe extern "C" fn(buffer: *mut *mut u8, size: *mut usize, maxNumRecords: *mut usize),
>;
pub type CUpti_BuffersCallbackCompleteFunc = ::std::option::Option<
    unsafe extern "C" fn(
        context: CUcontext,
        streamId: u32,
        buffer: *mut u8,
        size: usize,
        validSize: usize,
    ),
>;
#[repr(C)]
#[derive(Debug, Default, Copy, Clone)]
pub struct CUpti_BufferCallbackRequestInfo {
    pub structSize: usize,
}
pub type CUpti_BuffersCallbackRequestFunc_v2 = ::std::option::Option<
    unsafe extern "C" fn(
        buffer: *mut *mut u8,
        size: *mut usize,
        maxNumRecords: *mut usize,
        pBufferRequestInfo: *mut CUpti_BufferCallbackRequestInfo,
    ),
>;
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_BufferCallbackCompleteInfo {
    pub structSize: usize,
    pub threadId: u64,
    pub ppRecordLayouts: *mut *mut CUpti_ActivityRecordLayout,
    pub numRecordLayouts: usize,
}
impl Default for CUpti_BufferCallbackCompleteInfo {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
pub type CUpti_BuffersCallbackCompleteFunc_v2 = ::std::option::Option<
    unsafe extern "C" fn(
        buffer: *mut u8,
        size: usize,
        validSize: usize,
        pBufferCompleteInfo: *mut CUpti_BufferCallbackCompleteInfo,
    ),
>;
pub const CUPTI_DEVICE_VIRTUALIZATION_MODE_NONE: CUpti_DeviceVirtualizationMode = 0;
pub const CUPTI_DEVICE_VIRTUALIZATION_MODE_PASS_THROUGH: CUpti_DeviceVirtualizationMode = 1;
pub const CUPTI_DEVICE_VIRTUALIZATION_MODE_VIRTUAL_GPU: CUpti_DeviceVirtualizationMode = 2;
pub const CUPTI_DEVICE_VIRTUALIZATION_MODE_FORCE_INT: CUpti_DeviceVirtualizationMode = 2147483647;
pub type CUpti_DeviceVirtualizationMode = ::std::os::raw::c_int;
pub type CUpti_TimestampCallbackFunc = ::std::option::Option<unsafe extern "C" fn() -> u64>;
#[repr(C)]
#[derive(Copy, Clone)]
pub struct CUpti_ActivityOverhead {
    pub kind: CUpti_ActivityKind,
    pub overheadKind: CUpti_ActivityOverheadKind,
    pub objectKind: CUpti_ActivityObjectKind,
    pub objectId: CUpti_ActivityObjectKindId,
    pub start: u64,
    pub end: u64,
}
impl Default for CUpti_ActivityOverhead {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
#[repr(C)]
#[derive(Copy, Clone)]
pub struct CUpti_ActivityOverhead2 {
    pub kind: CUpti_ActivityKind,
    pub overheadKind: CUpti_ActivityOverheadKind,
    pub objectKind: CUpti_ActivityObjectKind,
    pub objectId: CUpti_ActivityObjectKindId,
    pub start: u64,
    pub end: u64,
    pub correlationId: u32,
    pub reserved0: u32,
}
impl Default for CUpti_ActivityOverhead2 {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_ActivityDevice {
    pub kind: CUpti_ActivityKind,
    pub flags: CUpti_ActivityFlag,
    pub globalMemoryBandwidth: u64,
    pub globalMemorySize: u64,
    pub constantMemorySize: u32,
    pub l2CacheSize: u32,
    pub numThreadsPerWarp: u32,
    pub coreClockRate: u32,
    pub numMemcpyEngines: u32,
    pub numMultiprocessors: u32,
    pub maxIPC: u32,
    pub maxWarpsPerMultiprocessor: u32,
    pub maxBlocksPerMultiprocessor: u32,
    pub maxRegistersPerBlock: u32,
    pub maxSharedMemoryPerBlock: u32,
    pub maxThreadsPerBlock: u32,
    pub maxBlockDimX: u32,
    pub maxBlockDimY: u32,
    pub maxBlockDimZ: u32,
    pub maxGridDimX: u32,
    pub maxGridDimY: u32,
    pub maxGridDimZ: u32,
    pub computeCapabilityMajor: u32,
    pub computeCapabilityMinor: u32,
    pub id: u32,
    pub pad: u32,
    pub name: *const ::std::os::raw::c_char,
}
impl Default for CUpti_ActivityDevice {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_ActivityDevice2 {
    pub kind: CUpti_ActivityKind,
    pub flags: CUpti_ActivityFlag,
    pub globalMemoryBandwidth: u64,
    pub globalMemorySize: u64,
    pub constantMemorySize: u32,
    pub l2CacheSize: u32,
    pub numThreadsPerWarp: u32,
    pub coreClockRate: u32,
    pub numMemcpyEngines: u32,
    pub numMultiprocessors: u32,
    pub maxIPC: u32,
    pub maxWarpsPerMultiprocessor: u32,
    pub maxBlocksPerMultiprocessor: u32,
    pub maxSharedMemoryPerMultiprocessor: u32,
    pub maxRegistersPerMultiprocessor: u32,
    pub maxRegistersPerBlock: u32,
    pub maxSharedMemoryPerBlock: u32,
    pub maxThreadsPerBlock: u32,
    pub maxBlockDimX: u32,
    pub maxBlockDimY: u32,
    pub maxBlockDimZ: u32,
    pub maxGridDimX: u32,
    pub maxGridDimY: u32,
    pub maxGridDimZ: u32,
    pub computeCapabilityMajor: u32,
    pub computeCapabilityMinor: u32,
    pub id: u32,
    pub eccEnabled: u32,
    pub uuid: CUuuid,
    pub name: *const ::std::os::raw::c_char,
}
impl Default for CUpti_ActivityDevice2 {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_ActivityDevice3 {
    pub kind: CUpti_ActivityKind,
    pub flags: CUpti_ActivityFlag,
    pub globalMemoryBandwidth: u64,
    pub globalMemorySize: u64,
    pub constantMemorySize: u32,
    pub l2CacheSize: u32,
    pub numThreadsPerWarp: u32,
    pub coreClockRate: u32,
    pub numMemcpyEngines: u32,
    pub numMultiprocessors: u32,
    pub maxIPC: u32,
    pub maxWarpsPerMultiprocessor: u32,
    pub maxBlocksPerMultiprocessor: u32,
    pub maxSharedMemoryPerMultiprocessor: u32,
    pub maxRegistersPerMultiprocessor: u32,
    pub maxRegistersPerBlock: u32,
    pub maxSharedMemoryPerBlock: u32,
    pub maxThreadsPerBlock: u32,
    pub maxBlockDimX: u32,
    pub maxBlockDimY: u32,
    pub maxBlockDimZ: u32,
    pub maxGridDimX: u32,
    pub maxGridDimY: u32,
    pub maxGridDimZ: u32,
    pub computeCapabilityMajor: u32,
    pub computeCapabilityMinor: u32,
    pub id: u32,
    pub eccEnabled: u32,
    pub uuid: CUuuid,
    pub name: *const ::std::os::raw::c_char,
    pub isCudaVisible: u8,
    pub reserved: [u8; 7usize],
}
impl Default for CUpti_ActivityDevice3 {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_ActivityDevice4 {
    pub kind: CUpti_ActivityKind,
    pub flags: CUpti_ActivityFlag,
    pub globalMemoryBandwidth: u64,
    pub globalMemorySize: u64,
    pub constantMemorySize: u32,
    pub l2CacheSize: u32,
    pub numThreadsPerWarp: u32,
    pub coreClockRate: u32,
    pub numMemcpyEngines: u32,
    pub numMultiprocessors: u32,
    pub maxIPC: u32,
    pub maxWarpsPerMultiprocessor: u32,
    pub maxBlocksPerMultiprocessor: u32,
    pub maxSharedMemoryPerMultiprocessor: u32,
    pub maxRegistersPerMultiprocessor: u32,
    pub maxRegistersPerBlock: u32,
    pub maxSharedMemoryPerBlock: u32,
    pub maxThreadsPerBlock: u32,
    pub maxBlockDimX: u32,
    pub maxBlockDimY: u32,
    pub maxBlockDimZ: u32,
    pub maxGridDimX: u32,
    pub maxGridDimY: u32,
    pub maxGridDimZ: u32,
    pub computeCapabilityMajor: u32,
    pub computeCapabilityMinor: u32,
    pub id: u32,
    pub eccEnabled: u32,
    pub uuid: CUuuid,
    pub name: *const ::std::os::raw::c_char,
    pub isCudaVisible: u8,
    pub isMigEnabled: u8,
    pub reserved: [u8; 6usize],
    pub gpuInstanceId: u32,
    pub computeInstanceId: u32,
    pub migUuid: CUuuid,
}
impl Default for CUpti_ActivityDevice4 {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_ActivityDevice5 {
    pub kind: CUpti_ActivityKind,
    pub flags: CUpti_ActivityFlag,
    pub globalMemoryBandwidth: u64,
    pub globalMemorySize: u64,
    pub constantMemorySize: u32,
    pub l2CacheSize: u32,
    pub numThreadsPerWarp: u32,
    pub coreClockRate: u32,
    pub numMemcpyEngines: u32,
    pub numMultiprocessors: u32,
    pub maxIPC: u32,
    pub maxWarpsPerMultiprocessor: u32,
    pub maxBlocksPerMultiprocessor: u32,
    pub maxSharedMemoryPerMultiprocessor: u32,
    pub maxRegistersPerMultiprocessor: u32,
    pub maxRegistersPerBlock: u32,
    pub maxSharedMemoryPerBlock: u32,
    pub maxThreadsPerBlock: u32,
    pub maxBlockDimX: u32,
    pub maxBlockDimY: u32,
    pub maxBlockDimZ: u32,
    pub maxGridDimX: u32,
    pub maxGridDimY: u32,
    pub maxGridDimZ: u32,
    pub computeCapabilityMajor: u32,
    pub computeCapabilityMinor: u32,
    pub id: u32,
    pub eccEnabled: u32,
    pub uuid: CUuuid,
    pub name: *const ::std::os::raw::c_char,
    pub isCudaVisible: u8,
    pub isMigEnabled: u8,
    pub reserved: [u8; 6usize],
    pub gpuInstanceId: u32,
    pub computeInstanceId: u32,
    pub migUuid: CUuuid,
    pub isNumaNode: u32,
    pub numaId: u32,
}
impl Default for CUpti_ActivityDevice5 {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_ActivityKernel {
    pub kind: CUpti_ActivityKind,
    pub cacheConfigRequested: u8,
    pub cacheConfigExecuted: u8,
    pub registersPerThread: u16,
    pub start: u64,
    pub end: u64,
    pub deviceId: u32,
    pub contextId: u32,
    pub streamId: u32,
    pub gridX: i32,
    pub gridY: i32,
    pub gridZ: i32,
    pub blockX: i32,
    pub blockY: i32,
    pub blockZ: i32,
    pub staticSharedMemory: i32,
    pub dynamicSharedMemory: i32,
    pub localMemoryPerThread: u32,
    pub localMemoryTotal: u32,
    pub correlationId: u32,
    pub runtimeCorrelationId: u32,
    pub pad: u32,
    pub name: *const ::std::os::raw::c_char,
    pub reserved0: *mut ::std::os::raw::c_void,
}
impl Default for CUpti_ActivityKernel {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
#[repr(C)]
#[derive(Copy, Clone)]
pub struct CUpti_ActivityKernel2 {
    pub kind: CUpti_ActivityKind,
    pub cacheConfig: CUpti_ActivityKernel2__bindgen_ty_1,
    pub sharedMemoryConfig: u8,
    pub registersPerThread: u16,
    pub start: u64,
    pub end: u64,
    pub completed: u64,
    pub deviceId: u32,
    pub contextId: u32,
    pub streamId: u32,
    pub gridX: i32,
    pub gridY: i32,
    pub gridZ: i32,
    pub blockX: i32,
    pub blockY: i32,
    pub blockZ: i32,
    pub staticSharedMemory: i32,
    pub dynamicSharedMemory: i32,
    pub localMemoryPerThread: u32,
    pub localMemoryTotal: u32,
    pub correlationId: u32,
    pub gridId: i64,
    pub name: *const ::std::os::raw::c_char,
    pub reserved0: *mut ::std::os::raw::c_void,
}
#[repr(C)]
#[derive(Copy, Clone)]
pub union CUpti_ActivityKernel2__bindgen_ty_1 {
    pub both: u8,
    pub config: CUpti_ActivityKernel2__bindgen_ty_1__bindgen_ty_1,
}
#[repr(C)]
#[derive(Debug, Default, Copy, Clone)]
pub struct CUpti_ActivityKernel2__bindgen_ty_1__bindgen_ty_1 {
    pub _bitfield_align_1: [u8; 0],
    pub _bitfield_1: __BindgenBitfieldUnit<[u8; 1usize]>,
}
impl CUpti_ActivityKernel2__bindgen_ty_1__bindgen_ty_1 {
    #[inline]
    pub fn requested(&self) -> u8 {
        unsafe { ::std::mem::transmute(self._bitfield_1.get(0usize, 4u8) as u8) }
    }
    #[inline]
    pub fn set_requested(&mut self, val: u8) {
        unsafe {
            let val: u8 = ::std::mem::transmute(val);
            self._bitfield_1.set(0usize, 4u8, val as u64)
        }
    }
    #[inline]
    pub unsafe fn requested_raw(this: *const Self) -> u8 {
        unsafe {
            ::std::mem::transmute(<__BindgenBitfieldUnit<[u8; 1usize]>>::raw_get(
                ::std::ptr::addr_of!((*this)._bitfield_1),
                0usize,
                4u8,
            ) as u8)
        }
    }
    #[inline]
    pub unsafe fn set_requested_raw(this: *mut Self, val: u8) {
        unsafe {
            let val: u8 = ::std::mem::transmute(val);
            <__BindgenBitfieldUnit<[u8; 1usize]>>::raw_set(
                ::std::ptr::addr_of_mut!((*this)._bitfield_1),
                0usize,
                4u8,
                val as u64,
            )
        }
    }
    #[inline]
    pub fn executed(&self) -> u8 {
        unsafe { ::std::mem::transmute(self._bitfield_1.get(4usize, 4u8) as u8) }
    }
    #[inline]
    pub fn set_executed(&mut self, val: u8) {
        unsafe {
            let val: u8 = ::std::mem::transmute(val);
            self._bitfield_1.set(4usize, 4u8, val as u64)
        }
    }
    #[inline]
    pub unsafe fn executed_raw(this: *const Self) -> u8 {
        unsafe {
            ::std::mem::transmute(<__BindgenBitfieldUnit<[u8; 1usize]>>::raw_get(
                ::std::ptr::addr_of!((*this)._bitfield_1),
                4usize,
                4u8,
            ) as u8)
        }
    }
    #[inline]
    pub unsafe fn set_executed_raw(this: *mut Self, val: u8) {
        unsafe {
            let val: u8 = ::std::mem::transmute(val);
            <__BindgenBitfieldUnit<[u8; 1usize]>>::raw_set(
                ::std::ptr::addr_of_mut!((*this)._bitfield_1),
                4usize,
                4u8,
                val as u64,
            )
        }
    }
    #[inline]
    pub fn new_bitfield_1(requested: u8, executed: u8) -> __BindgenBitfieldUnit<[u8; 1usize]> {
        let mut __bindgen_bitfield_unit: __BindgenBitfieldUnit<[u8; 1usize]> = Default::default();
        __bindgen_bitfield_unit.set(0usize, 4u8, {
            let requested: u8 = unsafe { ::std::mem::transmute(requested) };
            requested as u64
        });
        __bindgen_bitfield_unit.set(4usize, 4u8, {
            let executed: u8 = unsafe { ::std::mem::transmute(executed) };
            executed as u64
        });
        __bindgen_bitfield_unit
    }
}
impl Default for CUpti_ActivityKernel2__bindgen_ty_1 {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
impl Default for CUpti_ActivityKernel2 {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
#[repr(C)]
#[derive(Copy, Clone)]
pub struct CUpti_ActivityKernel3 {
    pub kind: CUpti_ActivityKind,
    pub cacheConfig: CUpti_ActivityKernel3__bindgen_ty_1,
    pub sharedMemoryConfig: u8,
    pub registersPerThread: u16,
    pub partitionedGlobalCacheRequested: CUpti_ActivityPartitionedGlobalCacheConfig,
    pub partitionedGlobalCacheExecuted: CUpti_ActivityPartitionedGlobalCacheConfig,
    pub start: u64,
    pub end: u64,
    pub completed: u64,
    pub deviceId: u32,
    pub contextId: u32,
    pub streamId: u32,
    pub gridX: i32,
    pub gridY: i32,
    pub gridZ: i32,
    pub blockX: i32,
    pub blockY: i32,
    pub blockZ: i32,
    pub staticSharedMemory: i32,
    pub dynamicSharedMemory: i32,
    pub localMemoryPerThread: u32,
    pub localMemoryTotal: u32,
    pub correlationId: u32,
    pub gridId: i64,
    pub name: *const ::std::os::raw::c_char,
    pub reserved0: *mut ::std::os::raw::c_void,
}
#[repr(C)]
#[derive(Copy, Clone)]
pub union CUpti_ActivityKernel3__bindgen_ty_1 {
    pub both: u8,
    pub config: CUpti_ActivityKernel3__bindgen_ty_1__bindgen_ty_1,
}
#[repr(C)]
#[derive(Debug, Default, Copy, Clone)]
pub struct CUpti_ActivityKernel3__bindgen_ty_1__bindgen_ty_1 {
    pub _bitfield_align_1: [u8; 0],
    pub _bitfield_1: __BindgenBitfieldUnit<[u8; 1usize]>,
}
impl CUpti_ActivityKernel3__bindgen_ty_1__bindgen_ty_1 {
    #[inline]
    pub fn requested(&self) -> u8 {
        unsafe { ::std::mem::transmute(self._bitfield_1.get(0usize, 4u8) as u8) }
    }
    #[inline]
    pub fn set_requested(&mut self, val: u8) {
        unsafe {
            let val: u8 = ::std::mem::transmute(val);
            self._bitfield_1.set(0usize, 4u8, val as u64)
        }
    }
    #[inline]
    pub unsafe fn requested_raw(this: *const Self) -> u8 {
        unsafe {
            ::std::mem::transmute(<__BindgenBitfieldUnit<[u8; 1usize]>>::raw_get(
                ::std::ptr::addr_of!((*this)._bitfield_1),
                0usize,
                4u8,
            ) as u8)
        }
    }
    #[inline]
    pub unsafe fn set_requested_raw(this: *mut Self, val: u8) {
        unsafe {
            let val: u8 = ::std::mem::transmute(val);
            <__BindgenBitfieldUnit<[u8; 1usize]>>::raw_set(
                ::std::ptr::addr_of_mut!((*this)._bitfield_1),
                0usize,
                4u8,
                val as u64,
            )
        }
    }
    #[inline]
    pub fn executed(&self) -> u8 {
        unsafe { ::std::mem::transmute(self._bitfield_1.get(4usize, 4u8) as u8) }
    }
    #[inline]
    pub fn set_executed(&mut self, val: u8) {
        unsafe {
            let val: u8 = ::std::mem::transmute(val);
            self._bitfield_1.set(4usize, 4u8, val as u64)
        }
    }
    #[inline]
    pub unsafe fn executed_raw(this: *const Self) -> u8 {
        unsafe {
            ::std::mem::transmute(<__BindgenBitfieldUnit<[u8; 1usize]>>::raw_get(
                ::std::ptr::addr_of!((*this)._bitfield_1),
                4usize,
                4u8,
            ) as u8)
        }
    }
    #[inline]
    pub unsafe fn set_executed_raw(this: *mut Self, val: u8) {
        unsafe {
            let val: u8 = ::std::mem::transmute(val);
            <__BindgenBitfieldUnit<[u8; 1usize]>>::raw_set(
                ::std::ptr::addr_of_mut!((*this)._bitfield_1),
                4usize,
                4u8,
                val as u64,
            )
        }
    }
    #[inline]
    pub fn new_bitfield_1(requested: u8, executed: u8) -> __BindgenBitfieldUnit<[u8; 1usize]> {
        let mut __bindgen_bitfield_unit: __BindgenBitfieldUnit<[u8; 1usize]> = Default::default();
        __bindgen_bitfield_unit.set(0usize, 4u8, {
            let requested: u8 = unsafe { ::std::mem::transmute(requested) };
            requested as u64
        });
        __bindgen_bitfield_unit.set(4usize, 4u8, {
            let executed: u8 = unsafe { ::std::mem::transmute(executed) };
            executed as u64
        });
        __bindgen_bitfield_unit
    }
}
impl Default for CUpti_ActivityKernel3__bindgen_ty_1 {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
impl Default for CUpti_ActivityKernel3 {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
#[repr(C)]
#[derive(Copy, Clone)]
pub struct CUpti_ActivityKernel4 {
    pub kind: CUpti_ActivityKind,
    pub cacheConfig: CUpti_ActivityKernel4__bindgen_ty_1,
    pub sharedMemoryConfig: u8,
    pub registersPerThread: u16,
    pub partitionedGlobalCacheRequested: CUpti_ActivityPartitionedGlobalCacheConfig,
    pub partitionedGlobalCacheExecuted: CUpti_ActivityPartitionedGlobalCacheConfig,
    pub start: u64,
    pub end: u64,
    pub completed: u64,
    pub deviceId: u32,
    pub contextId: u32,
    pub streamId: u32,
    pub gridX: i32,
    pub gridY: i32,
    pub gridZ: i32,
    pub blockX: i32,
    pub blockY: i32,
    pub blockZ: i32,
    pub staticSharedMemory: i32,
    pub dynamicSharedMemory: i32,
    pub localMemoryPerThread: u32,
    pub localMemoryTotal: u32,
    pub correlationId: u32,
    pub gridId: i64,
    pub name: *const ::std::os::raw::c_char,
    pub reserved0: *mut ::std::os::raw::c_void,
    pub queued: u64,
    pub submitted: u64,
    pub launchType: u8,
    pub isSharedMemoryCarveoutRequested: u8,
    pub sharedMemoryCarveoutRequested: u8,
    pub padding: u8,
    pub sharedMemoryExecuted: u32,
}
#[repr(C)]
#[derive(Copy, Clone)]
pub union CUpti_ActivityKernel4__bindgen_ty_1 {
    pub both: u8,
    pub config: CUpti_ActivityKernel4__bindgen_ty_1__bindgen_ty_1,
}
#[repr(C)]
#[derive(Debug, Default, Copy, Clone)]
pub struct CUpti_ActivityKernel4__bindgen_ty_1__bindgen_ty_1 {
    pub _bitfield_align_1: [u8; 0],
    pub _bitfield_1: __BindgenBitfieldUnit<[u8; 1usize]>,
}
impl CUpti_ActivityKernel4__bindgen_ty_1__bindgen_ty_1 {
    #[inline]
    pub fn requested(&self) -> u8 {
        unsafe { ::std::mem::transmute(self._bitfield_1.get(0usize, 4u8) as u8) }
    }
    #[inline]
    pub fn set_requested(&mut self, val: u8) {
        unsafe {
            let val: u8 = ::std::mem::transmute(val);
            self._bitfield_1.set(0usize, 4u8, val as u64)
        }
    }
    #[inline]
    pub unsafe fn requested_raw(this: *const Self) -> u8 {
        unsafe {
            ::std::mem::transmute(<__BindgenBitfieldUnit<[u8; 1usize]>>::raw_get(
                ::std::ptr::addr_of!((*this)._bitfield_1),
                0usize,
                4u8,
            ) as u8)
        }
    }
    #[inline]
    pub unsafe fn set_requested_raw(this: *mut Self, val: u8) {
        unsafe {
            let val: u8 = ::std::mem::transmute(val);
            <__BindgenBitfieldUnit<[u8; 1usize]>>::raw_set(
                ::std::ptr::addr_of_mut!((*this)._bitfield_1),
                0usize,
                4u8,
                val as u64,
            )
        }
    }
    #[inline]
    pub fn executed(&self) -> u8 {
        unsafe { ::std::mem::transmute(self._bitfield_1.get(4usize, 4u8) as u8) }
    }
    #[inline]
    pub fn set_executed(&mut self, val: u8) {
        unsafe {
            let val: u8 = ::std::mem::transmute(val);
            self._bitfield_1.set(4usize, 4u8, val as u64)
        }
    }
    #[inline]
    pub unsafe fn executed_raw(this: *const Self) -> u8 {
        unsafe {
            ::std::mem::transmute(<__BindgenBitfieldUnit<[u8; 1usize]>>::raw_get(
                ::std::ptr::addr_of!((*this)._bitfield_1),
                4usize,
                4u8,
            ) as u8)
        }
    }
    #[inline]
    pub unsafe fn set_executed_raw(this: *mut Self, val: u8) {
        unsafe {
            let val: u8 = ::std::mem::transmute(val);
            <__BindgenBitfieldUnit<[u8; 1usize]>>::raw_set(
                ::std::ptr::addr_of_mut!((*this)._bitfield_1),
                4usize,
                4u8,
                val as u64,
            )
        }
    }
    #[inline]
    pub fn new_bitfield_1(requested: u8, executed: u8) -> __BindgenBitfieldUnit<[u8; 1usize]> {
        let mut __bindgen_bitfield_unit: __BindgenBitfieldUnit<[u8; 1usize]> = Default::default();
        __bindgen_bitfield_unit.set(0usize, 4u8, {
            let requested: u8 = unsafe { ::std::mem::transmute(requested) };
            requested as u64
        });
        __bindgen_bitfield_unit.set(4usize, 4u8, {
            let executed: u8 = unsafe { ::std::mem::transmute(executed) };
            executed as u64
        });
        __bindgen_bitfield_unit
    }
}
impl Default for CUpti_ActivityKernel4__bindgen_ty_1 {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
impl Default for CUpti_ActivityKernel4 {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
#[repr(C)]
#[derive(Copy, Clone)]
pub struct CUpti_ActivityKernel5 {
    pub kind: CUpti_ActivityKind,
    pub cacheConfig: CUpti_ActivityKernel5__bindgen_ty_1,
    pub sharedMemoryConfig: u8,
    pub registersPerThread: u16,
    pub partitionedGlobalCacheRequested: CUpti_ActivityPartitionedGlobalCacheConfig,
    pub partitionedGlobalCacheExecuted: CUpti_ActivityPartitionedGlobalCacheConfig,
    pub start: u64,
    pub end: u64,
    pub completed: u64,
    pub deviceId: u32,
    pub contextId: u32,
    pub streamId: u32,
    pub gridX: i32,
    pub gridY: i32,
    pub gridZ: i32,
    pub blockX: i32,
    pub blockY: i32,
    pub blockZ: i32,
    pub staticSharedMemory: i32,
    pub dynamicSharedMemory: i32,
    pub localMemoryPerThread: u32,
    pub localMemoryTotal: u32,
    pub correlationId: u32,
    pub gridId: i64,
    pub name: *const ::std::os::raw::c_char,
    pub reserved0: *mut ::std::os::raw::c_void,
    pub queued: u64,
    pub submitted: u64,
    pub launchType: u8,
    pub isSharedMemoryCarveoutRequested: u8,
    pub sharedMemoryCarveoutRequested: u8,
    pub padding: u8,
    pub sharedMemoryExecuted: u32,
    pub graphNodeId: u64,
    pub shmemLimitConfig: CUpti_FuncShmemLimitConfig,
    pub graphId: u32,
}
#[repr(C)]
#[derive(Copy, Clone)]
pub union CUpti_ActivityKernel5__bindgen_ty_1 {
    pub both: u8,
    pub config: CUpti_ActivityKernel5__bindgen_ty_1__bindgen_ty_1,
}
#[repr(C)]
#[derive(Debug, Default, Copy, Clone)]
pub struct CUpti_ActivityKernel5__bindgen_ty_1__bindgen_ty_1 {
    pub _bitfield_align_1: [u8; 0],
    pub _bitfield_1: __BindgenBitfieldUnit<[u8; 1usize]>,
}
impl CUpti_ActivityKernel5__bindgen_ty_1__bindgen_ty_1 {
    #[inline]
    pub fn requested(&self) -> u8 {
        unsafe { ::std::mem::transmute(self._bitfield_1.get(0usize, 4u8) as u8) }
    }
    #[inline]
    pub fn set_requested(&mut self, val: u8) {
        unsafe {
            let val: u8 = ::std::mem::transmute(val);
            self._bitfield_1.set(0usize, 4u8, val as u64)
        }
    }
    #[inline]
    pub unsafe fn requested_raw(this: *const Self) -> u8 {
        unsafe {
            ::std::mem::transmute(<__BindgenBitfieldUnit<[u8; 1usize]>>::raw_get(
                ::std::ptr::addr_of!((*this)._bitfield_1),
                0usize,
                4u8,
            ) as u8)
        }
    }
    #[inline]
    pub unsafe fn set_requested_raw(this: *mut Self, val: u8) {
        unsafe {
            let val: u8 = ::std::mem::transmute(val);
            <__BindgenBitfieldUnit<[u8; 1usize]>>::raw_set(
                ::std::ptr::addr_of_mut!((*this)._bitfield_1),
                0usize,
                4u8,
                val as u64,
            )
        }
    }
    #[inline]
    pub fn executed(&self) -> u8 {
        unsafe { ::std::mem::transmute(self._bitfield_1.get(4usize, 4u8) as u8) }
    }
    #[inline]
    pub fn set_executed(&mut self, val: u8) {
        unsafe {
            let val: u8 = ::std::mem::transmute(val);
            self._bitfield_1.set(4usize, 4u8, val as u64)
        }
    }
    #[inline]
    pub unsafe fn executed_raw(this: *const Self) -> u8 {
        unsafe {
            ::std::mem::transmute(<__BindgenBitfieldUnit<[u8; 1usize]>>::raw_get(
                ::std::ptr::addr_of!((*this)._bitfield_1),
                4usize,
                4u8,
            ) as u8)
        }
    }
    #[inline]
    pub unsafe fn set_executed_raw(this: *mut Self, val: u8) {
        unsafe {
            let val: u8 = ::std::mem::transmute(val);
            <__BindgenBitfieldUnit<[u8; 1usize]>>::raw_set(
                ::std::ptr::addr_of_mut!((*this)._bitfield_1),
                4usize,
                4u8,
                val as u64,
            )
        }
    }
    #[inline]
    pub fn new_bitfield_1(requested: u8, executed: u8) -> __BindgenBitfieldUnit<[u8; 1usize]> {
        let mut __bindgen_bitfield_unit: __BindgenBitfieldUnit<[u8; 1usize]> = Default::default();
        __bindgen_bitfield_unit.set(0usize, 4u8, {
            let requested: u8 = unsafe { ::std::mem::transmute(requested) };
            requested as u64
        });
        __bindgen_bitfield_unit.set(4usize, 4u8, {
            let executed: u8 = unsafe { ::std::mem::transmute(executed) };
            executed as u64
        });
        __bindgen_bitfield_unit
    }
}
impl Default for CUpti_ActivityKernel5__bindgen_ty_1 {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
impl Default for CUpti_ActivityKernel5 {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
#[repr(C)]
#[derive(Copy, Clone)]
pub struct CUpti_ActivityKernel6 {
    pub kind: CUpti_ActivityKind,
    pub cacheConfig: CUpti_ActivityKernel6__bindgen_ty_1,
    pub sharedMemoryConfig: u8,
    pub registersPerThread: u16,
    pub partitionedGlobalCacheRequested: CUpti_ActivityPartitionedGlobalCacheConfig,
    pub partitionedGlobalCacheExecuted: CUpti_ActivityPartitionedGlobalCacheConfig,
    pub start: u64,
    pub end: u64,
    pub completed: u64,
    pub deviceId: u32,
    pub contextId: u32,
    pub streamId: u32,
    pub gridX: i32,
    pub gridY: i32,
    pub gridZ: i32,
    pub blockX: i32,
    pub blockY: i32,
    pub blockZ: i32,
    pub staticSharedMemory: i32,
    pub dynamicSharedMemory: i32,
    pub localMemoryPerThread: u32,
    pub localMemoryTotal: u32,
    pub correlationId: u32,
    pub gridId: i64,
    pub name: *const ::std::os::raw::c_char,
    pub reserved0: *mut ::std::os::raw::c_void,
    pub queued: u64,
    pub submitted: u64,
    pub launchType: u8,
    pub isSharedMemoryCarveoutRequested: u8,
    pub sharedMemoryCarveoutRequested: u8,
    pub padding: u8,
    pub sharedMemoryExecuted: u32,
    pub graphNodeId: u64,
    pub shmemLimitConfig: CUpti_FuncShmemLimitConfig,
    pub graphId: u32,
    pub pAccessPolicyWindow: *mut CUaccessPolicyWindow,
}
#[repr(C)]
#[derive(Copy, Clone)]
pub union CUpti_ActivityKernel6__bindgen_ty_1 {
    pub both: u8,
    pub config: CUpti_ActivityKernel6__bindgen_ty_1__bindgen_ty_1,
}
#[repr(C)]
#[derive(Debug, Default, Copy, Clone)]
pub struct CUpti_ActivityKernel6__bindgen_ty_1__bindgen_ty_1 {
    pub _bitfield_align_1: [u8; 0],
    pub _bitfield_1: __BindgenBitfieldUnit<[u8; 1usize]>,
}
impl CUpti_ActivityKernel6__bindgen_ty_1__bindgen_ty_1 {
    #[inline]
    pub fn requested(&self) -> u8 {
        unsafe { ::std::mem::transmute(self._bitfield_1.get(0usize, 4u8) as u8) }
    }
    #[inline]
    pub fn set_requested(&mut self, val: u8) {
        unsafe {
            let val: u8 = ::std::mem::transmute(val);
            self._bitfield_1.set(0usize, 4u8, val as u64)
        }
    }
    #[inline]
    pub unsafe fn requested_raw(this: *const Self) -> u8 {
        unsafe {
            ::std::mem::transmute(<__BindgenBitfieldUnit<[u8; 1usize]>>::raw_get(
                ::std::ptr::addr_of!((*this)._bitfield_1),
                0usize,
                4u8,
            ) as u8)
        }
    }
    #[inline]
    pub unsafe fn set_requested_raw(this: *mut Self, val: u8) {
        unsafe {
            let val: u8 = ::std::mem::transmute(val);
            <__BindgenBitfieldUnit<[u8; 1usize]>>::raw_set(
                ::std::ptr::addr_of_mut!((*this)._bitfield_1),
                0usize,
                4u8,
                val as u64,
            )
        }
    }
    #[inline]
    pub fn executed(&self) -> u8 {
        unsafe { ::std::mem::transmute(self._bitfield_1.get(4usize, 4u8) as u8) }
    }
    #[inline]
    pub fn set_executed(&mut self, val: u8) {
        unsafe {
            let val: u8 = ::std::mem::transmute(val);
            self._bitfield_1.set(4usize, 4u8, val as u64)
        }
    }
    #[inline]
    pub unsafe fn executed_raw(this: *const Self) -> u8 {
        unsafe {
            ::std::mem::transmute(<__BindgenBitfieldUnit<[u8; 1usize]>>::raw_get(
                ::std::ptr::addr_of!((*this)._bitfield_1),
                4usize,
                4u8,
            ) as u8)
        }
    }
    #[inline]
    pub unsafe fn set_executed_raw(this: *mut Self, val: u8) {
        unsafe {
            let val: u8 = ::std::mem::transmute(val);
            <__BindgenBitfieldUnit<[u8; 1usize]>>::raw_set(
                ::std::ptr::addr_of_mut!((*this)._bitfield_1),
                4usize,
                4u8,
                val as u64,
            )
        }
    }
    #[inline]
    pub fn new_bitfield_1(requested: u8, executed: u8) -> __BindgenBitfieldUnit<[u8; 1usize]> {
        let mut __bindgen_bitfield_unit: __BindgenBitfieldUnit<[u8; 1usize]> = Default::default();
        __bindgen_bitfield_unit.set(0usize, 4u8, {
            let requested: u8 = unsafe { ::std::mem::transmute(requested) };
            requested as u64
        });
        __bindgen_bitfield_unit.set(4usize, 4u8, {
            let executed: u8 = unsafe { ::std::mem::transmute(executed) };
            executed as u64
        });
        __bindgen_bitfield_unit
    }
}
impl Default for CUpti_ActivityKernel6__bindgen_ty_1 {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
impl Default for CUpti_ActivityKernel6 {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
#[repr(C)]
#[derive(Copy, Clone)]
pub struct CUpti_ActivityKernel7 {
    pub kind: CUpti_ActivityKind,
    pub cacheConfig: CUpti_ActivityKernel7__bindgen_ty_1,
    pub sharedMemoryConfig: u8,
    pub registersPerThread: u16,
    pub partitionedGlobalCacheRequested: CUpti_ActivityPartitionedGlobalCacheConfig,
    pub partitionedGlobalCacheExecuted: CUpti_ActivityPartitionedGlobalCacheConfig,
    pub start: u64,
    pub end: u64,
    pub completed: u64,
    pub deviceId: u32,
    pub contextId: u32,
    pub streamId: u32,
    pub gridX: i32,
    pub gridY: i32,
    pub gridZ: i32,
    pub blockX: i32,
    pub blockY: i32,
    pub blockZ: i32,
    pub staticSharedMemory: i32,
    pub dynamicSharedMemory: i32,
    pub localMemoryPerThread: u32,
    pub localMemoryTotal: u32,
    pub correlationId: u32,
    pub gridId: i64,
    pub name: *const ::std::os::raw::c_char,
    pub reserved0: *mut ::std::os::raw::c_void,
    pub queued: u64,
    pub submitted: u64,
    pub launchType: u8,
    pub isSharedMemoryCarveoutRequested: u8,
    pub sharedMemoryCarveoutRequested: u8,
    pub padding: u8,
    pub sharedMemoryExecuted: u32,
    pub graphNodeId: u64,
    pub shmemLimitConfig: CUpti_FuncShmemLimitConfig,
    pub graphId: u32,
    pub pAccessPolicyWindow: *mut CUaccessPolicyWindow,
    pub channelID: u32,
    pub channelType: CUpti_ChannelType,
}
#[repr(C)]
#[derive(Copy, Clone)]
pub union CUpti_ActivityKernel7__bindgen_ty_1 {
    pub both: u8,
    pub config: CUpti_ActivityKernel7__bindgen_ty_1__bindgen_ty_1,
}
#[repr(C)]
#[derive(Debug, Default, Copy, Clone)]
pub struct CUpti_ActivityKernel7__bindgen_ty_1__bindgen_ty_1 {
    pub _bitfield_align_1: [u8; 0],
    pub _bitfield_1: __BindgenBitfieldUnit<[u8; 1usize]>,
}
impl CUpti_ActivityKernel7__bindgen_ty_1__bindgen_ty_1 {
    #[inline]
    pub fn requested(&self) -> u8 {
        unsafe { ::std::mem::transmute(self._bitfield_1.get(0usize, 4u8) as u8) }
    }
    #[inline]
    pub fn set_requested(&mut self, val: u8) {
        unsafe {
            let val: u8 = ::std::mem::transmute(val);
            self._bitfield_1.set(0usize, 4u8, val as u64)
        }
    }
    #[inline]
    pub unsafe fn requested_raw(this: *const Self) -> u8 {
        unsafe {
            ::std::mem::transmute(<__BindgenBitfieldUnit<[u8; 1usize]>>::raw_get(
                ::std::ptr::addr_of!((*this)._bitfield_1),
                0usize,
                4u8,
            ) as u8)
        }
    }
    #[inline]
    pub unsafe fn set_requested_raw(this: *mut Self, val: u8) {
        unsafe {
            let val: u8 = ::std::mem::transmute(val);
            <__BindgenBitfieldUnit<[u8; 1usize]>>::raw_set(
                ::std::ptr::addr_of_mut!((*this)._bitfield_1),
                0usize,
                4u8,
                val as u64,
            )
        }
    }
    #[inline]
    pub fn executed(&self) -> u8 {
        unsafe { ::std::mem::transmute(self._bitfield_1.get(4usize, 4u8) as u8) }
    }
    #[inline]
    pub fn set_executed(&mut self, val: u8) {
        unsafe {
            let val: u8 = ::std::mem::transmute(val);
            self._bitfield_1.set(4usize, 4u8, val as u64)
        }
    }
    #[inline]
    pub unsafe fn executed_raw(this: *const Self) -> u8 {
        unsafe {
            ::std::mem::transmute(<__BindgenBitfieldUnit<[u8; 1usize]>>::raw_get(
                ::std::ptr::addr_of!((*this)._bitfield_1),
                4usize,
                4u8,
            ) as u8)
        }
    }
    #[inline]
    pub unsafe fn set_executed_raw(this: *mut Self, val: u8) {
        unsafe {
            let val: u8 = ::std::mem::transmute(val);
            <__BindgenBitfieldUnit<[u8; 1usize]>>::raw_set(
                ::std::ptr::addr_of_mut!((*this)._bitfield_1),
                4usize,
                4u8,
                val as u64,
            )
        }
    }
    #[inline]
    pub fn new_bitfield_1(requested: u8, executed: u8) -> __BindgenBitfieldUnit<[u8; 1usize]> {
        let mut __bindgen_bitfield_unit: __BindgenBitfieldUnit<[u8; 1usize]> = Default::default();
        __bindgen_bitfield_unit.set(0usize, 4u8, {
            let requested: u8 = unsafe { ::std::mem::transmute(requested) };
            requested as u64
        });
        __bindgen_bitfield_unit.set(4usize, 4u8, {
            let executed: u8 = unsafe { ::std::mem::transmute(executed) };
            executed as u64
        });
        __bindgen_bitfield_unit
    }
}
impl Default for CUpti_ActivityKernel7__bindgen_ty_1 {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
impl Default for CUpti_ActivityKernel7 {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
#[repr(C)]
#[derive(Copy, Clone)]
pub struct CUpti_ActivityKernel8 {
    pub kind: CUpti_ActivityKind,
    pub cacheConfig: CUpti_ActivityKernel8__bindgen_ty_1,
    pub sharedMemoryConfig: u8,
    pub registersPerThread: u16,
    pub partitionedGlobalCacheRequested: CUpti_ActivityPartitionedGlobalCacheConfig,
    pub partitionedGlobalCacheExecuted: CUpti_ActivityPartitionedGlobalCacheConfig,
    pub start: u64,
    pub end: u64,
    pub completed: u64,
    pub deviceId: u32,
    pub contextId: u32,
    pub streamId: u32,
    pub gridX: i32,
    pub gridY: i32,
    pub gridZ: i32,
    pub blockX: i32,
    pub blockY: i32,
    pub blockZ: i32,
    pub staticSharedMemory: i32,
    pub dynamicSharedMemory: i32,
    pub localMemoryPerThread: u32,
    pub localMemoryTotal: u32,
    pub correlationId: u32,
    pub gridId: i64,
    pub name: *const ::std::os::raw::c_char,
    pub reserved0: *mut ::std::os::raw::c_void,
    pub queued: u64,
    pub submitted: u64,
    pub launchType: u8,
    pub isSharedMemoryCarveoutRequested: u8,
    pub sharedMemoryCarveoutRequested: u8,
    pub padding: u8,
    pub sharedMemoryExecuted: u32,
    pub graphNodeId: u64,
    pub shmemLimitConfig: CUpti_FuncShmemLimitConfig,
    pub graphId: u32,
    pub pAccessPolicyWindow: *mut CUaccessPolicyWindow,
    pub channelID: u32,
    pub channelType: CUpti_ChannelType,
    pub clusterX: u32,
    pub clusterY: u32,
    pub clusterZ: u32,
    pub clusterSchedulingPolicy: u32,
    pub localMemoryTotal_v2: u64,
}
#[repr(C)]
#[derive(Copy, Clone)]
pub union CUpti_ActivityKernel8__bindgen_ty_1 {
    pub both: u8,
    pub config: CUpti_ActivityKernel8__bindgen_ty_1__bindgen_ty_1,
}
#[repr(C)]
#[derive(Debug, Default, Copy, Clone)]
pub struct CUpti_ActivityKernel8__bindgen_ty_1__bindgen_ty_1 {
    pub _bitfield_align_1: [u8; 0],
    pub _bitfield_1: __BindgenBitfieldUnit<[u8; 1usize]>,
}
impl CUpti_ActivityKernel8__bindgen_ty_1__bindgen_ty_1 {
    #[inline]
    pub fn requested(&self) -> u8 {
        unsafe { ::std::mem::transmute(self._bitfield_1.get(0usize, 4u8) as u8) }
    }
    #[inline]
    pub fn set_requested(&mut self, val: u8) {
        unsafe {
            let val: u8 = ::std::mem::transmute(val);
            self._bitfield_1.set(0usize, 4u8, val as u64)
        }
    }
    #[inline]
    pub unsafe fn requested_raw(this: *const Self) -> u8 {
        unsafe {
            ::std::mem::transmute(<__BindgenBitfieldUnit<[u8; 1usize]>>::raw_get(
                ::std::ptr::addr_of!((*this)._bitfield_1),
                0usize,
                4u8,
            ) as u8)
        }
    }
    #[inline]
    pub unsafe fn set_requested_raw(this: *mut Self, val: u8) {
        unsafe {
            let val: u8 = ::std::mem::transmute(val);
            <__BindgenBitfieldUnit<[u8; 1usize]>>::raw_set(
                ::std::ptr::addr_of_mut!((*this)._bitfield_1),
                0usize,
                4u8,
                val as u64,
            )
        }
    }
    #[inline]
    pub fn executed(&self) -> u8 {
        unsafe { ::std::mem::transmute(self._bitfield_1.get(4usize, 4u8) as u8) }
    }
    #[inline]
    pub fn set_executed(&mut self, val: u8) {
        unsafe {
            let val: u8 = ::std::mem::transmute(val);
            self._bitfield_1.set(4usize, 4u8, val as u64)
        }
    }
    #[inline]
    pub unsafe fn executed_raw(this: *const Self) -> u8 {
        unsafe {
            ::std::mem::transmute(<__BindgenBitfieldUnit<[u8; 1usize]>>::raw_get(
                ::std::ptr::addr_of!((*this)._bitfield_1),
                4usize,
                4u8,
            ) as u8)
        }
    }
    #[inline]
    pub unsafe fn set_executed_raw(this: *mut Self, val: u8) {
        unsafe {
            let val: u8 = ::std::mem::transmute(val);
            <__BindgenBitfieldUnit<[u8; 1usize]>>::raw_set(
                ::std::ptr::addr_of_mut!((*this)._bitfield_1),
                4usize,
                4u8,
                val as u64,
            )
        }
    }
    #[inline]
    pub fn new_bitfield_1(requested: u8, executed: u8) -> __BindgenBitfieldUnit<[u8; 1usize]> {
        let mut __bindgen_bitfield_unit: __BindgenBitfieldUnit<[u8; 1usize]> = Default::default();
        __bindgen_bitfield_unit.set(0usize, 4u8, {
            let requested: u8 = unsafe { ::std::mem::transmute(requested) };
            requested as u64
        });
        __bindgen_bitfield_unit.set(4usize, 4u8, {
            let executed: u8 = unsafe { ::std::mem::transmute(executed) };
            executed as u64
        });
        __bindgen_bitfield_unit
    }
}
impl Default for CUpti_ActivityKernel8__bindgen_ty_1 {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
impl Default for CUpti_ActivityKernel8 {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
#[repr(C)]
#[derive(Copy, Clone)]
pub struct CUpti_ActivityKernel9 {
    pub kind: CUpti_ActivityKind,
    pub cacheConfig: CUpti_ActivityKernel9__bindgen_ty_1,
    pub sharedMemoryConfig: u8,
    pub registersPerThread: u16,
    pub partitionedGlobalCacheRequested: CUpti_ActivityPartitionedGlobalCacheConfig,
    pub partitionedGlobalCacheExecuted: CUpti_ActivityPartitionedGlobalCacheConfig,
    pub start: u64,
    pub end: u64,
    pub completed: u64,
    pub deviceId: u32,
    pub contextId: u32,
    pub streamId: u32,
    pub gridX: i32,
    pub gridY: i32,
    pub gridZ: i32,
    pub blockX: i32,
    pub blockY: i32,
    pub blockZ: i32,
    pub staticSharedMemory: i32,
    pub dynamicSharedMemory: i32,
    pub localMemoryPerThread: u32,
    pub localMemoryTotal: u32,
    pub correlationId: u32,
    pub gridId: i64,
    pub name: *const ::std::os::raw::c_char,
    pub reserved0: *mut ::std::os::raw::c_void,
    pub queued: u64,
    pub submitted: u64,
    pub launchType: u8,
    pub isSharedMemoryCarveoutRequested: u8,
    pub sharedMemoryCarveoutRequested: u8,
    pub padding: u8,
    pub sharedMemoryExecuted: u32,
    pub graphNodeId: u64,
    pub shmemLimitConfig: CUpti_FuncShmemLimitConfig,
    pub graphId: u32,
    pub pAccessPolicyWindow: *mut CUaccessPolicyWindow,
    pub channelID: u32,
    pub channelType: CUpti_ChannelType,
    pub clusterX: u32,
    pub clusterY: u32,
    pub clusterZ: u32,
    pub clusterSchedulingPolicy: u32,
    pub localMemoryTotal_v2: u64,
    pub maxPotentialClusterSize: u32,
    pub maxActiveClusters: u32,
}
#[repr(C)]
#[derive(Copy, Clone)]
pub union CUpti_ActivityKernel9__bindgen_ty_1 {
    pub both: u8,
    pub config: CUpti_ActivityKernel9__bindgen_ty_1__bindgen_ty_1,
}
#[repr(C)]
#[derive(Debug, Default, Copy, Clone)]
pub struct CUpti_ActivityKernel9__bindgen_ty_1__bindgen_ty_1 {
    pub _bitfield_align_1: [u8; 0],
    pub _bitfield_1: __BindgenBitfieldUnit<[u8; 1usize]>,
}
impl CUpti_ActivityKernel9__bindgen_ty_1__bindgen_ty_1 {
    #[inline]
    pub fn requested(&self) -> u8 {
        unsafe { ::std::mem::transmute(self._bitfield_1.get(0usize, 4u8) as u8) }
    }
    #[inline]
    pub fn set_requested(&mut self, val: u8) {
        unsafe {
            let val: u8 = ::std::mem::transmute(val);
            self._bitfield_1.set(0usize, 4u8, val as u64)
        }
    }
    #[inline]
    pub unsafe fn requested_raw(this: *const Self) -> u8 {
        unsafe {
            ::std::mem::transmute(<__BindgenBitfieldUnit<[u8; 1usize]>>::raw_get(
                ::std::ptr::addr_of!((*this)._bitfield_1),
                0usize,
                4u8,
            ) as u8)
        }
    }
    #[inline]
    pub unsafe fn set_requested_raw(this: *mut Self, val: u8) {
        unsafe {
            let val: u8 = ::std::mem::transmute(val);
            <__BindgenBitfieldUnit<[u8; 1usize]>>::raw_set(
                ::std::ptr::addr_of_mut!((*this)._bitfield_1),
                0usize,
                4u8,
                val as u64,
            )
        }
    }
    #[inline]
    pub fn executed(&self) -> u8 {
        unsafe { ::std::mem::transmute(self._bitfield_1.get(4usize, 4u8) as u8) }
    }
    #[inline]
    pub fn set_executed(&mut self, val: u8) {
        unsafe {
            let val: u8 = ::std::mem::transmute(val);
            self._bitfield_1.set(4usize, 4u8, val as u64)
        }
    }
    #[inline]
    pub unsafe fn executed_raw(this: *const Self) -> u8 {
        unsafe {
            ::std::mem::transmute(<__BindgenBitfieldUnit<[u8; 1usize]>>::raw_get(
                ::std::ptr::addr_of!((*this)._bitfield_1),
                4usize,
                4u8,
            ) as u8)
        }
    }
    #[inline]
    pub unsafe fn set_executed_raw(this: *mut Self, val: u8) {
        unsafe {
            let val: u8 = ::std::mem::transmute(val);
            <__BindgenBitfieldUnit<[u8; 1usize]>>::raw_set(
                ::std::ptr::addr_of_mut!((*this)._bitfield_1),
                4usize,
                4u8,
                val as u64,
            )
        }
    }
    #[inline]
    pub fn new_bitfield_1(requested: u8, executed: u8) -> __BindgenBitfieldUnit<[u8; 1usize]> {
        let mut __bindgen_bitfield_unit: __BindgenBitfieldUnit<[u8; 1usize]> = Default::default();
        __bindgen_bitfield_unit.set(0usize, 4u8, {
            let requested: u8 = unsafe { ::std::mem::transmute(requested) };
            requested as u64
        });
        __bindgen_bitfield_unit.set(4usize, 4u8, {
            let executed: u8 = unsafe { ::std::mem::transmute(executed) };
            executed as u64
        });
        __bindgen_bitfield_unit
    }
}
impl Default for CUpti_ActivityKernel9__bindgen_ty_1 {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
impl Default for CUpti_ActivityKernel9 {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
#[repr(C)]
#[derive(Copy, Clone)]
pub struct CUpti_ActivityKernel10 {
    pub kind: CUpti_ActivityKind,
    pub cacheConfig: CUpti_ActivityKernel10__bindgen_ty_1,
    pub sharedMemoryConfig: u8,
    pub registersPerThread: u16,
    pub partitionedGlobalCacheRequested: CUpti_ActivityPartitionedGlobalCacheConfig,
    pub partitionedGlobalCacheExecuted: CUpti_ActivityPartitionedGlobalCacheConfig,
    pub start: u64,
    pub end: u64,
    pub completed: u64,
    pub deviceId: u32,
    pub contextId: u32,
    pub streamId: u32,
    pub gridX: i32,
    pub gridY: i32,
    pub gridZ: i32,
    pub blockX: i32,
    pub blockY: i32,
    pub blockZ: i32,
    pub staticSharedMemory: i32,
    pub dynamicSharedMemory: i32,
    pub localMemoryPerThread: u32,
    pub localMemoryTotal: u32,
    pub correlationId: u32,
    pub gridId: i64,
    pub name: *const ::std::os::raw::c_char,
    pub reserved0: *mut ::std::os::raw::c_void,
    pub queued: u64,
    pub submitted: u64,
    pub launchType: u8,
    pub isSharedMemoryCarveoutRequested: u8,
    pub sharedMemoryCarveoutRequested: u8,
    pub padding: u8,
    pub sharedMemoryExecuted: u32,
    pub graphNodeId: u64,
    pub shmemLimitConfig: CUpti_FuncShmemLimitConfig,
    pub graphId: u32,
    pub pAccessPolicyWindow: *mut CUaccessPolicyWindow,
    pub channelID: u32,
    pub channelType: CUpti_ChannelType,
    pub clusterX: u32,
    pub clusterY: u32,
    pub clusterZ: u32,
    pub clusterSchedulingPolicy: u32,
    pub localMemoryTotal_v2: u64,
    pub maxPotentialClusterSize: u32,
    pub maxActiveClusters: u32,
    pub isDeviceLaunched: u8,
    pub padding3: [u8; 7usize],
}
#[repr(C)]
#[derive(Copy, Clone)]
pub union CUpti_ActivityKernel10__bindgen_ty_1 {
    pub both: u8,
    pub config: CUpti_ActivityKernel10__bindgen_ty_1__bindgen_ty_1,
}
#[repr(C)]
#[derive(Debug, Default, Copy, Clone)]
pub struct CUpti_ActivityKernel10__bindgen_ty_1__bindgen_ty_1 {
    pub _bitfield_align_1: [u8; 0],
    pub _bitfield_1: __BindgenBitfieldUnit<[u8; 1usize]>,
}
impl CUpti_ActivityKernel10__bindgen_ty_1__bindgen_ty_1 {
    #[inline]
    pub fn requested(&self) -> u8 {
        unsafe { ::std::mem::transmute(self._bitfield_1.get(0usize, 4u8) as u8) }
    }
    #[inline]
    pub fn set_requested(&mut self, val: u8) {
        unsafe {
            let val: u8 = ::std::mem::transmute(val);
            self._bitfield_1.set(0usize, 4u8, val as u64)
        }
    }
    #[inline]
    pub unsafe fn requested_raw(this: *const Self) -> u8 {
        unsafe {
            ::std::mem::transmute(<__BindgenBitfieldUnit<[u8; 1usize]>>::raw_get(
                ::std::ptr::addr_of!((*this)._bitfield_1),
                0usize,
                4u8,
            ) as u8)
        }
    }
    #[inline]
    pub unsafe fn set_requested_raw(this: *mut Self, val: u8) {
        unsafe {
            let val: u8 = ::std::mem::transmute(val);
            <__BindgenBitfieldUnit<[u8; 1usize]>>::raw_set(
                ::std::ptr::addr_of_mut!((*this)._bitfield_1),
                0usize,
                4u8,
                val as u64,
            )
        }
    }
    #[inline]
    pub fn executed(&self) -> u8 {
        unsafe { ::std::mem::transmute(self._bitfield_1.get(4usize, 4u8) as u8) }
    }
    #[inline]
    pub fn set_executed(&mut self, val: u8) {
        unsafe {
            let val: u8 = ::std::mem::transmute(val);
            self._bitfield_1.set(4usize, 4u8, val as u64)
        }
    }
    #[inline]
    pub unsafe fn executed_raw(this: *const Self) -> u8 {
        unsafe {
            ::std::mem::transmute(<__BindgenBitfieldUnit<[u8; 1usize]>>::raw_get(
                ::std::ptr::addr_of!((*this)._bitfield_1),
                4usize,
                4u8,
            ) as u8)
        }
    }
    #[inline]
    pub unsafe fn set_executed_raw(this: *mut Self, val: u8) {
        unsafe {
            let val: u8 = ::std::mem::transmute(val);
            <__BindgenBitfieldUnit<[u8; 1usize]>>::raw_set(
                ::std::ptr::addr_of_mut!((*this)._bitfield_1),
                4usize,
                4u8,
                val as u64,
            )
        }
    }
    #[inline]
    pub fn new_bitfield_1(requested: u8, executed: u8) -> __BindgenBitfieldUnit<[u8; 1usize]> {
        let mut __bindgen_bitfield_unit: __BindgenBitfieldUnit<[u8; 1usize]> = Default::default();
        __bindgen_bitfield_unit.set(0usize, 4u8, {
            let requested: u8 = unsafe { ::std::mem::transmute(requested) };
            requested as u64
        });
        __bindgen_bitfield_unit.set(4usize, 4u8, {
            let executed: u8 = unsafe { ::std::mem::transmute(executed) };
            executed as u64
        });
        __bindgen_bitfield_unit
    }
}
impl Default for CUpti_ActivityKernel10__bindgen_ty_1 {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
impl Default for CUpti_ActivityKernel10 {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
#[repr(C)]
#[derive(Copy, Clone)]
pub struct CUpti_ActivityKernel11 {
    pub kind: CUpti_ActivityKind,
    pub cacheConfig: CUpti_ActivityKernel11__bindgen_ty_1,
    pub sharedMemoryConfig: u8,
    pub registersPerThread: u16,
    pub partitionedGlobalCacheRequested: CUpti_ActivityPartitionedGlobalCacheConfig,
    pub partitionedGlobalCacheExecuted: CUpti_ActivityPartitionedGlobalCacheConfig,
    pub start: u64,
    pub end: u64,
    pub completed: u64,
    pub deviceId: u32,
    pub contextId: u32,
    pub streamId: u32,
    pub gridX: i32,
    pub gridY: i32,
    pub gridZ: i32,
    pub blockX: i32,
    pub blockY: i32,
    pub blockZ: i32,
    pub staticSharedMemory: i32,
    pub dynamicSharedMemory: i32,
    pub localMemoryPerThread: u32,
    pub localMemoryTotal: u32,
    pub correlationId: u32,
    pub gridId: i64,
    pub name: *const ::std::os::raw::c_char,
    pub reserved0: *mut ::std::os::raw::c_void,
    pub queued: u64,
    pub submitted: u64,
    pub launchType: u8,
    pub isSharedMemoryCarveoutRequested: u8,
    pub sharedMemoryCarveoutRequested: u8,
    pub padding: u8,
    pub sharedMemoryExecuted: u32,
    pub graphNodeId: u64,
    pub shmemLimitConfig: CUpti_FuncShmemLimitConfig,
    pub graphId: u32,
    pub pAccessPolicyWindow: *mut CUaccessPolicyWindow,
    pub channelID: u32,
    pub channelType: CUpti_ChannelType,
    pub clusterX: u32,
    pub clusterY: u32,
    pub clusterZ: u32,
    pub clusterSchedulingPolicy: u32,
    pub localMemoryTotal_v2: u64,
    pub maxPotentialClusterSize: u32,
    pub maxActiveClusters: u32,
    pub isDeviceLaunched: u8,
    pub padding3: [u8; 7usize],
    pub priority: i32,
    pub padding4: u32,
}
#[repr(C)]
#[derive(Copy, Clone)]
pub union CUpti_ActivityKernel11__bindgen_ty_1 {
    pub both: u8,
    pub config: CUpti_ActivityKernel11__bindgen_ty_1__bindgen_ty_1,
}
#[repr(C)]
#[derive(Debug, Default, Copy, Clone)]
pub struct CUpti_ActivityKernel11__bindgen_ty_1__bindgen_ty_1 {
    pub _bitfield_align_1: [u8; 0],
    pub _bitfield_1: __BindgenBitfieldUnit<[u8; 1usize]>,
}
impl CUpti_ActivityKernel11__bindgen_ty_1__bindgen_ty_1 {
    #[inline]
    pub fn requested(&self) -> u8 {
        unsafe { ::std::mem::transmute(self._bitfield_1.get(0usize, 4u8) as u8) }
    }
    #[inline]
    pub fn set_requested(&mut self, val: u8) {
        unsafe {
            let val: u8 = ::std::mem::transmute(val);
            self._bitfield_1.set(0usize, 4u8, val as u64)
        }
    }
    #[inline]
    pub unsafe fn requested_raw(this: *const Self) -> u8 {
        unsafe {
            ::std::mem::transmute(<__BindgenBitfieldUnit<[u8; 1usize]>>::raw_get(
                ::std::ptr::addr_of!((*this)._bitfield_1),
                0usize,
                4u8,
            ) as u8)
        }
    }
    #[inline]
    pub unsafe fn set_requested_raw(this: *mut Self, val: u8) {
        unsafe {
            let val: u8 = ::std::mem::transmute(val);
            <__BindgenBitfieldUnit<[u8; 1usize]>>::raw_set(
                ::std::ptr::addr_of_mut!((*this)._bitfield_1),
                0usize,
                4u8,
                val as u64,
            )
        }
    }
    #[inline]
    pub fn executed(&self) -> u8 {
        unsafe { ::std::mem::transmute(self._bitfield_1.get(4usize, 4u8) as u8) }
    }
    #[inline]
    pub fn set_executed(&mut self, val: u8) {
        unsafe {
            let val: u8 = ::std::mem::transmute(val);
            self._bitfield_1.set(4usize, 4u8, val as u64)
        }
    }
    #[inline]
    pub unsafe fn executed_raw(this: *const Self) -> u8 {
        unsafe {
            ::std::mem::transmute(<__BindgenBitfieldUnit<[u8; 1usize]>>::raw_get(
                ::std::ptr::addr_of!((*this)._bitfield_1),
                4usize,
                4u8,
            ) as u8)
        }
    }
    #[inline]
    pub unsafe fn set_executed_raw(this: *mut Self, val: u8) {
        unsafe {
            let val: u8 = ::std::mem::transmute(val);
            <__BindgenBitfieldUnit<[u8; 1usize]>>::raw_set(
                ::std::ptr::addr_of_mut!((*this)._bitfield_1),
                4usize,
                4u8,
                val as u64,
            )
        }
    }
    #[inline]
    pub fn new_bitfield_1(requested: u8, executed: u8) -> __BindgenBitfieldUnit<[u8; 1usize]> {
        let mut __bindgen_bitfield_unit: __BindgenBitfieldUnit<[u8; 1usize]> = Default::default();
        __bindgen_bitfield_unit.set(0usize, 4u8, {
            let requested: u8 = unsafe { ::std::mem::transmute(requested) };
            requested as u64
        });
        __bindgen_bitfield_unit.set(4usize, 4u8, {
            let executed: u8 = unsafe { ::std::mem::transmute(executed) };
            executed as u64
        });
        __bindgen_bitfield_unit
    }
}
impl Default for CUpti_ActivityKernel11__bindgen_ty_1 {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
impl Default for CUpti_ActivityKernel11 {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
#[repr(C)]
#[derive(Copy, Clone)]
pub struct CUpti_ActivityKernel12 {
    pub kind: CUpti_ActivityKind,
    pub cacheConfig: CUpti_ActivityKernel12__bindgen_ty_1,
    pub sharedMemoryConfig: u8,
    pub registersPerThread: u16,
    pub partitionedGlobalCacheRequested: CUpti_ActivityPartitionedGlobalCacheConfig,
    pub partitionedGlobalCacheExecuted: CUpti_ActivityPartitionedGlobalCacheConfig,
    pub start: u64,
    pub end: u64,
    pub completed: u64,
    pub deviceId: u32,
    pub contextId: u32,
    pub streamId: u32,
    pub gridX: i32,
    pub gridY: i32,
    pub gridZ: i32,
    pub blockX: i32,
    pub blockY: i32,
    pub blockZ: i32,
    pub staticSharedMemory: i32,
    pub dynamicSharedMemory: i32,
    pub localMemoryPerThread: u32,
    pub localMemoryTotal: u32,
    pub correlationId: u32,
    pub gridId: i64,
    pub name: *const ::std::os::raw::c_char,
    pub reserved0: *mut ::std::os::raw::c_void,
    pub queued: u64,
    pub submitted: u64,
    pub launchType: u8,
    pub isSharedMemoryCarveoutRequested: u8,
    pub sharedMemoryCarveoutRequested: u8,
    pub padding: u8,
    pub sharedMemoryExecuted: u32,
    pub graphNodeId: u64,
    pub shmemLimitConfig: CUpti_FuncShmemLimitConfig,
    pub graphId: u32,
    pub pAccessPolicyWindow: *mut CUaccessPolicyWindow,
    pub channelID: u32,
    pub channelType: CUpti_ChannelType,
    pub clusterX: u32,
    pub clusterY: u32,
    pub clusterZ: u32,
    pub clusterSchedulingPolicy: u32,
    pub localMemoryTotal_v2: u64,
    pub maxPotentialClusterSize: u32,
    pub maxActiveClusters: u32,
    pub isDeviceLaunched: u8,
    pub padding3: [u8; 7usize],
    pub priority: i32,
    pub padding4: u32,
    pub executionModel: u32,
    pub padding5: u32,
}
#[repr(C)]
#[derive(Copy, Clone)]
pub union CUpti_ActivityKernel12__bindgen_ty_1 {
    pub both: u8,
    pub config: CUpti_ActivityKernel12__bindgen_ty_1__bindgen_ty_1,
}
#[repr(C)]
#[derive(Debug, Default, Copy, Clone)]
pub struct CUpti_ActivityKernel12__bindgen_ty_1__bindgen_ty_1 {
    pub _bitfield_align_1: [u8; 0],
    pub _bitfield_1: __BindgenBitfieldUnit<[u8; 1usize]>,
}
impl CUpti_ActivityKernel12__bindgen_ty_1__bindgen_ty_1 {
    #[inline]
    pub fn requested(&self) -> u8 {
        unsafe { ::std::mem::transmute(self._bitfield_1.get(0usize, 4u8) as u8) }
    }
    #[inline]
    pub fn set_requested(&mut self, val: u8) {
        unsafe {
            let val: u8 = ::std::mem::transmute(val);
            self._bitfield_1.set(0usize, 4u8, val as u64)
        }
    }
    #[inline]
    pub unsafe fn requested_raw(this: *const Self) -> u8 {
        unsafe {
            ::std::mem::transmute(<__BindgenBitfieldUnit<[u8; 1usize]>>::raw_get(
                ::std::ptr::addr_of!((*this)._bitfield_1),
                0usize,
                4u8,
            ) as u8)
        }
    }
    #[inline]
    pub unsafe fn set_requested_raw(this: *mut Self, val: u8) {
        unsafe {
            let val: u8 = ::std::mem::transmute(val);
            <__BindgenBitfieldUnit<[u8; 1usize]>>::raw_set(
                ::std::ptr::addr_of_mut!((*this)._bitfield_1),
                0usize,
                4u8,
                val as u64,
            )
        }
    }
    #[inline]
    pub fn executed(&self) -> u8 {
        unsafe { ::std::mem::transmute(self._bitfield_1.get(4usize, 4u8) as u8) }
    }
    #[inline]
    pub fn set_executed(&mut self, val: u8) {
        unsafe {
            let val: u8 = ::std::mem::transmute(val);
            self._bitfield_1.set(4usize, 4u8, val as u64)
        }
    }
    #[inline]
    pub unsafe fn executed_raw(this: *const Self) -> u8 {
        unsafe {
            ::std::mem::transmute(<__BindgenBitfieldUnit<[u8; 1usize]>>::raw_get(
                ::std::ptr::addr_of!((*this)._bitfield_1),
                4usize,
                4u8,
            ) as u8)
        }
    }
    #[inline]
    pub unsafe fn set_executed_raw(this: *mut Self, val: u8) {
        unsafe {
            let val: u8 = ::std::mem::transmute(val);
            <__BindgenBitfieldUnit<[u8; 1usize]>>::raw_set(
                ::std::ptr::addr_of_mut!((*this)._bitfield_1),
                4usize,
                4u8,
                val as u64,
            )
        }
    }
    #[inline]
    pub fn new_bitfield_1(requested: u8, executed: u8) -> __BindgenBitfieldUnit<[u8; 1usize]> {
        let mut __bindgen_bitfield_unit: __BindgenBitfieldUnit<[u8; 1usize]> = Default::default();
        __bindgen_bitfield_unit.set(0usize, 4u8, {
            let requested: u8 = unsafe { ::std::mem::transmute(requested) };
            requested as u64
        });
        __bindgen_bitfield_unit.set(4usize, 4u8, {
            let executed: u8 = unsafe { ::std::mem::transmute(executed) };
            executed as u64
        });
        __bindgen_bitfield_unit
    }
}
impl Default for CUpti_ActivityKernel12__bindgen_ty_1 {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
impl Default for CUpti_ActivityKernel12 {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_ActivityMemcpy {
    pub kind: CUpti_ActivityKind,
    pub copyKind: u8,
    pub srcKind: u8,
    pub dstKind: u8,
    pub flags: u8,
    pub bytes: u64,
    pub start: u64,
    pub end: u64,
    pub deviceId: u32,
    pub contextId: u32,
    pub streamId: u32,
    pub correlationId: u32,
    pub runtimeCorrelationId: u32,
    pub pad: u32,
    pub reserved0: *mut ::std::os::raw::c_void,
}
impl Default for CUpti_ActivityMemcpy {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_ActivityMemcpy3 {
    pub kind: CUpti_ActivityKind,
    pub copyKind: u8,
    pub srcKind: u8,
    pub dstKind: u8,
    pub flags: u8,
    pub bytes: u64,
    pub start: u64,
    pub end: u64,
    pub deviceId: u32,
    pub contextId: u32,
    pub streamId: u32,
    pub correlationId: u32,
    pub runtimeCorrelationId: u32,
    pub pad: u32,
    pub reserved0: *mut ::std::os::raw::c_void,
    pub graphNodeId: u64,
}
impl Default for CUpti_ActivityMemcpy3 {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_ActivityMemcpy4 {
    pub kind: CUpti_ActivityKind,
    pub copyKind: u8,
    pub srcKind: u8,
    pub dstKind: u8,
    pub flags: u8,
    pub bytes: u64,
    pub start: u64,
    pub end: u64,
    pub deviceId: u32,
    pub contextId: u32,
    pub streamId: u32,
    pub correlationId: u32,
    pub runtimeCorrelationId: u32,
    pub pad: u32,
    pub reserved0: *mut ::std::os::raw::c_void,
    pub graphNodeId: u64,
    pub graphId: u32,
    pub padding: u32,
}
impl Default for CUpti_ActivityMemcpy4 {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_ActivityMemcpyPtoP {
    pub kind: CUpti_ActivityKind,
    pub copyKind: u8,
    pub srcKind: u8,
    pub dstKind: u8,
    pub flags: u8,
    pub bytes: u64,
    pub start: u64,
    pub end: u64,
    pub deviceId: u32,
    pub contextId: u32,
    pub streamId: u32,
    pub srcDeviceId: u32,
    pub srcContextId: u32,
    pub dstDeviceId: u32,
    pub dstContextId: u32,
    pub correlationId: u32,
    pub reserved0: *mut ::std::os::raw::c_void,
}
impl Default for CUpti_ActivityMemcpyPtoP {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
pub type CUpti_ActivityMemcpy2 = CUpti_ActivityMemcpyPtoP;
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_ActivityMemcpyPtoP2 {
    pub kind: CUpti_ActivityKind,
    pub copyKind: u8,
    pub srcKind: u8,
    pub dstKind: u8,
    pub flags: u8,
    pub bytes: u64,
    pub start: u64,
    pub end: u64,
    pub deviceId: u32,
    pub contextId: u32,
    pub streamId: u32,
    pub srcDeviceId: u32,
    pub srcContextId: u32,
    pub dstDeviceId: u32,
    pub dstContextId: u32,
    pub correlationId: u32,
    pub reserved0: *mut ::std::os::raw::c_void,
    pub graphNodeId: u64,
}
impl Default for CUpti_ActivityMemcpyPtoP2 {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_ActivityMemcpyPtoP3 {
    pub kind: CUpti_ActivityKind,
    pub copyKind: u8,
    pub srcKind: u8,
    pub dstKind: u8,
    pub flags: u8,
    pub bytes: u64,
    pub start: u64,
    pub end: u64,
    pub deviceId: u32,
    pub contextId: u32,
    pub streamId: u32,
    pub srcDeviceId: u32,
    pub srcContextId: u32,
    pub dstDeviceId: u32,
    pub dstContextId: u32,
    pub correlationId: u32,
    pub reserved0: *mut ::std::os::raw::c_void,
    pub graphNodeId: u64,
    pub graphId: u32,
    pub padding: u32,
}
impl Default for CUpti_ActivityMemcpyPtoP3 {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_ActivityMemset {
    pub kind: CUpti_ActivityKind,
    pub value: u32,
    pub bytes: u64,
    pub start: u64,
    pub end: u64,
    pub deviceId: u32,
    pub contextId: u32,
    pub streamId: u32,
    pub correlationId: u32,
    pub flags: u16,
    pub memoryKind: u16,
    pub pad: u32,
    pub reserved0: *mut ::std::os::raw::c_void,
}
impl Default for CUpti_ActivityMemset {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_ActivityMemset2 {
    pub kind: CUpti_ActivityKind,
    pub value: u32,
    pub bytes: u64,
    pub start: u64,
    pub end: u64,
    pub deviceId: u32,
    pub contextId: u32,
    pub streamId: u32,
    pub correlationId: u32,
    pub flags: u16,
    pub memoryKind: u16,
    pub pad: u32,
    pub reserved0: *mut ::std::os::raw::c_void,
    pub graphNodeId: u64,
}
impl Default for CUpti_ActivityMemset2 {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_ActivityMemset3 {
    pub kind: CUpti_ActivityKind,
    pub value: u32,
    pub bytes: u64,
    pub start: u64,
    pub end: u64,
    pub deviceId: u32,
    pub contextId: u32,
    pub streamId: u32,
    pub correlationId: u32,
    pub flags: u16,
    pub memoryKind: u16,
    pub pad: u32,
    pub reserved0: *mut ::std::os::raw::c_void,
    pub graphNodeId: u64,
    pub graphId: u32,
    pub padding: u32,
}
impl Default for CUpti_ActivityMemset3 {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_ActivityMemset4 {
    pub kind: CUpti_ActivityKind,
    pub value: u32,
    pub bytes: u64,
    pub start: u64,
    pub end: u64,
    pub deviceId: u32,
    pub contextId: u32,
    pub streamId: u32,
    pub correlationId: u32,
    pub flags: u16,
    pub memoryKind: u16,
    pub pad: u32,
    pub reserved0: *mut ::std::os::raw::c_void,
    pub graphNodeId: u64,
    pub graphId: u32,
    pub channelID: u32,
    pub channelType: CUpti_ChannelType,
    pub isDeviceLaunched: u8,
    pub pad2: [u8; 3usize],
}
impl Default for CUpti_ActivityMemset4 {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
#[repr(C)]
#[derive(Copy, Clone)]
pub struct CUpti_ActivityMemory2 {
    pub kind: CUpti_ActivityKind,
    pub memoryOperationType: CUpti_ActivityMemoryOperationType,
    pub memoryKind: CUpti_ActivityMemoryKind,
    pub correlationId: u32,
    pub address: u64,
    pub bytes: u64,
    pub timestamp: u64,
    pub PC: u64,
    pub processId: u32,
    pub deviceId: u32,
    pub contextId: u32,
    pub streamId: u32,
    pub name: *const ::std::os::raw::c_char,
    pub isAsync: u32,
    pub pad1: u32,
    pub memoryPoolConfig: CUpti_ActivityMemory2__bindgen_ty_1,
}
#[repr(C)]
#[derive(Copy, Clone)]
pub struct CUpti_ActivityMemory2__bindgen_ty_1 {
    pub memoryPoolType: CUpti_ActivityMemoryPoolType,
    pub pad2: u32,
    pub address: u64,
    pub releaseThreshold: u64,
    pub pool: CUpti_ActivityMemory2__bindgen_ty_1__bindgen_ty_1,
}
#[repr(C)]
#[derive(Copy, Clone)]
pub union CUpti_ActivityMemory2__bindgen_ty_1__bindgen_ty_1 {
    pub size: u64,
    pub processId: u64,
}
impl Default for CUpti_ActivityMemory2__bindgen_ty_1__bindgen_ty_1 {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
impl Default for CUpti_ActivityMemory2__bindgen_ty_1 {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
impl Default for CUpti_ActivityMemory2 {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
#[repr(C)]
#[derive(Copy, Clone)]
pub struct CUpti_ActivityMemory3 {
    pub kind: CUpti_ActivityKind,
    pub memoryOperationType: CUpti_ActivityMemoryOperationType,
    pub memoryKind: CUpti_ActivityMemoryKind,
    pub correlationId: u32,
    pub address: u64,
    pub bytes: u64,
    pub timestamp: u64,
    pub PC: u64,
    pub processId: u32,
    pub deviceId: u32,
    pub contextId: u32,
    pub streamId: u32,
    pub name: *const ::std::os::raw::c_char,
    pub isAsync: u32,
    pub pad1: u32,
    pub memoryPoolConfig: CUpti_ActivityMemory3__bindgen_ty_1,
}
#[repr(C)]
#[derive(Copy, Clone)]
pub struct CUpti_ActivityMemory3__bindgen_ty_1 {
    pub memoryPoolType: CUpti_ActivityMemoryPoolType,
    pub pad2: u32,
    pub address: u64,
    pub releaseThreshold: u64,
    pub pool: CUpti_ActivityMemory3__bindgen_ty_1__bindgen_ty_1,
    pub utilizedSize: u64,
}
#[repr(C)]
#[derive(Copy, Clone)]
pub union CUpti_ActivityMemory3__bindgen_ty_1__bindgen_ty_1 {
    pub size: u64,
    pub processId: u64,
}
impl Default for CUpti_ActivityMemory3__bindgen_ty_1__bindgen_ty_1 {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
impl Default for CUpti_ActivityMemory3__bindgen_ty_1 {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
impl Default for CUpti_ActivityMemory3 {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_ActivityMemoryPool {
    pub kind: CUpti_ActivityKind,
    pub memoryPoolOperationType: CUpti_ActivityMemoryPoolOperationType,
    pub memoryPoolType: CUpti_ActivityMemoryPoolType,
    pub correlationId: u32,
    pub processId: u32,
    pub deviceId: u32,
    pub minBytesToKeep: usize,
    pub address: u64,
    pub size: u64,
    pub releaseThreshold: u64,
    pub timestamp: u64,
}
impl Default for CUpti_ActivityMemoryPool {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_ActivityMemoryPool2 {
    pub kind: CUpti_ActivityKind,
    pub memoryPoolOperationType: CUpti_ActivityMemoryPoolOperationType,
    pub memoryPoolType: CUpti_ActivityMemoryPoolType,
    pub correlationId: u32,
    pub processId: u32,
    pub deviceId: u32,
    pub minBytesToKeep: usize,
    pub address: u64,
    pub size: u64,
    pub releaseThreshold: u64,
    pub timestamp: u64,
    pub utilizedSize: u64,
}
impl Default for CUpti_ActivityMemoryPool2 {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
#[repr(C)]
#[derive(Copy, Clone)]
pub struct CUpti_ActivityMarker {
    pub kind: CUpti_ActivityKind,
    pub flags: CUpti_ActivityFlag,
    pub timestamp: u64,
    pub id: u32,
    pub objectKind: CUpti_ActivityObjectKind,
    pub objectId: CUpti_ActivityObjectKindId,
    pub pad: u32,
    pub name: *const ::std::os::raw::c_char,
}
impl Default for CUpti_ActivityMarker {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_ActivityGlobalAccess {
    pub kind: CUpti_ActivityKind,
    pub flags: CUpti_ActivityFlag,
    pub sourceLocatorId: u32,
    pub correlationId: u32,
    pub pcOffset: u32,
    pub executed: u32,
    pub threadsExecuted: u64,
    pub l2_transactions: u64,
}
impl Default for CUpti_ActivityGlobalAccess {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_ActivityGlobalAccess2 {
    pub kind: CUpti_ActivityKind,
    pub flags: CUpti_ActivityFlag,
    pub sourceLocatorId: u32,
    pub correlationId: u32,
    pub functionId: u32,
    pub pcOffset: u32,
    pub threadsExecuted: u64,
    pub l2_transactions: u64,
    pub theoreticalL2Transactions: u64,
    pub executed: u32,
    pub pad: u32,
}
impl Default for CUpti_ActivityGlobalAccess2 {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_ActivityBranch {
    pub kind: CUpti_ActivityKind,
    pub sourceLocatorId: u32,
    pub correlationId: u32,
    pub pcOffset: u32,
    pub executed: u32,
    pub diverged: u32,
    pub threadsExecuted: u64,
}
impl Default for CUpti_ActivityBranch {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
#[repr(C)]
#[repr(align(8))]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_ActivityPCSampling {
    pub kind: CUpti_ActivityKind,
    pub flags: CUpti_ActivityFlag,
    pub sourceLocatorId: u32,
    pub correlationId: u32,
    pub functionId: u32,
    pub pcOffset: u32,
    pub samples: u32,
    pub stallReason: CUpti_ActivityPCSamplingStallReason,
}
impl Default for CUpti_ActivityPCSampling {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
#[repr(C)]
#[repr(align(8))]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_ActivityPCSampling2 {
    pub kind: CUpti_ActivityKind,
    pub flags: CUpti_ActivityFlag,
    pub sourceLocatorId: u32,
    pub correlationId: u32,
    pub functionId: u32,
    pub pcOffset: u32,
    pub latencySamples: u32,
    pub samples: u32,
    pub stallReason: CUpti_ActivityPCSamplingStallReason,
    pub pad: u32,
}
impl Default for CUpti_ActivityPCSampling2 {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_ActivityUnifiedMemoryCounter {
    pub kind: CUpti_ActivityKind,
    pub counterKind: CUpti_ActivityUnifiedMemoryCounterKind,
    pub scope: CUpti_ActivityUnifiedMemoryCounterScope,
    pub deviceId: u32,
    pub value: u64,
    pub timestamp: u64,
    pub processId: u32,
    pub pad: u32,
}
impl Default for CUpti_ActivityUnifiedMemoryCounter {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_ActivityUnifiedMemoryCounter2 {
    pub kind: CUpti_ActivityKind,
    pub counterKind: CUpti_ActivityUnifiedMemoryCounterKind,
    pub value: u64,
    pub start: u64,
    pub end: u64,
    pub address: u64,
    pub srcId: u32,
    pub dstId: u32,
    pub streamId: u32,
    pub processId: u32,
    pub flags: u32,
    pub pad: u32,
}
impl Default for CUpti_ActivityUnifiedMemoryCounter2 {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
#[repr(C)]
#[derive(Copy, Clone)]
pub struct CUpti_ActivityNvLink {
    pub kind: CUpti_ActivityKind,
    pub nvlinkVersion: u32,
    pub typeDev0: CUpti_DevType,
    pub typeDev1: CUpti_DevType,
    pub idDev0: CUpti_ActivityNvLink__bindgen_ty_1,
    pub idDev1: CUpti_ActivityNvLink__bindgen_ty_2,
    pub flag: u32,
    pub physicalNvLinkCount: u32,
    pub portDev0: [i8; 4usize],
    pub portDev1: [i8; 4usize],
    pub bandwidth: u64,
}
#[repr(C)]
#[derive(Copy, Clone)]
pub union CUpti_ActivityNvLink__bindgen_ty_1 {
    pub uuidDev: CUuuid,
    pub npu: CUpti_ActivityNvLink__bindgen_ty_1__bindgen_ty_1,
}
#[repr(C)]
#[derive(Debug, Default, Copy, Clone)]
pub struct CUpti_ActivityNvLink__bindgen_ty_1__bindgen_ty_1 {
    pub index: u32,
    pub domainId: u32,
}
impl Default for CUpti_ActivityNvLink__bindgen_ty_1 {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
#[repr(C)]
#[derive(Copy, Clone)]
pub union CUpti_ActivityNvLink__bindgen_ty_2 {
    pub uuidDev: CUuuid,
    pub npu: CUpti_ActivityNvLink__bindgen_ty_2__bindgen_ty_1,
}
#[repr(C)]
#[derive(Debug, Default, Copy, Clone)]
pub struct CUpti_ActivityNvLink__bindgen_ty_2__bindgen_ty_1 {
    pub index: u32,
    pub domainId: u32,
}
impl Default for CUpti_ActivityNvLink__bindgen_ty_2 {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
impl Default for CUpti_ActivityNvLink {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
#[repr(C)]
#[derive(Copy, Clone)]
pub struct CUpti_ActivityNvLink2 {
    pub kind: CUpti_ActivityKind,
    pub nvlinkVersion: u32,
    pub typeDev0: CUpti_DevType,
    pub typeDev1: CUpti_DevType,
    pub idDev0: CUpti_ActivityNvLink2__bindgen_ty_1,
    pub idDev1: CUpti_ActivityNvLink2__bindgen_ty_2,
    pub flag: u32,
    pub physicalNvLinkCount: u32,
    pub portDev0: [i8; 16usize],
    pub portDev1: [i8; 16usize],
    pub bandwidth: u64,
}
#[repr(C)]
#[derive(Copy, Clone)]
pub union CUpti_ActivityNvLink2__bindgen_ty_1 {
    pub uuidDev: CUuuid,
    pub npu: CUpti_ActivityNvLink2__bindgen_ty_1__bindgen_ty_1,
}
#[repr(C)]
#[derive(Debug, Default, Copy, Clone)]
pub struct CUpti_ActivityNvLink2__bindgen_ty_1__bindgen_ty_1 {
    pub index: u32,
    pub domainId: u32,
}
impl Default for CUpti_ActivityNvLink2__bindgen_ty_1 {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
#[repr(C)]
#[derive(Copy, Clone)]
pub union CUpti_ActivityNvLink2__bindgen_ty_2 {
    pub uuidDev: CUuuid,
    pub npu: CUpti_ActivityNvLink2__bindgen_ty_2__bindgen_ty_1,
}
#[repr(C)]
#[derive(Debug, Default, Copy, Clone)]
pub struct CUpti_ActivityNvLink2__bindgen_ty_2__bindgen_ty_1 {
    pub index: u32,
    pub domainId: u32,
}
impl Default for CUpti_ActivityNvLink2__bindgen_ty_2 {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
impl Default for CUpti_ActivityNvLink2 {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
#[repr(C)]
#[derive(Copy, Clone)]
pub struct CUpti_ActivityNvLink3 {
    pub kind: CUpti_ActivityKind,
    pub nvlinkVersion: u32,
    pub typeDev0: CUpti_DevType,
    pub typeDev1: CUpti_DevType,
    pub idDev0: CUpti_ActivityNvLink3__bindgen_ty_1,
    pub idDev1: CUpti_ActivityNvLink3__bindgen_ty_2,
    pub flag: u32,
    pub physicalNvLinkCount: u32,
    pub portDev0: [i8; 16usize],
    pub portDev1: [i8; 16usize],
    pub bandwidth: u64,
    pub nvswitchConnected: u8,
    pub pad: [u8; 7usize],
}
#[repr(C)]
#[derive(Copy, Clone)]
pub union CUpti_ActivityNvLink3__bindgen_ty_1 {
    pub uuidDev: CUuuid,
    pub npu: CUpti_ActivityNvLink3__bindgen_ty_1__bindgen_ty_1,
}
#[repr(C)]
#[derive(Debug, Default, Copy, Clone)]
pub struct CUpti_ActivityNvLink3__bindgen_ty_1__bindgen_ty_1 {
    pub index: u32,
    pub domainId: u32,
}
impl Default for CUpti_ActivityNvLink3__bindgen_ty_1 {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
#[repr(C)]
#[derive(Copy, Clone)]
pub union CUpti_ActivityNvLink3__bindgen_ty_2 {
    pub uuidDev: CUuuid,
    pub npu: CUpti_ActivityNvLink3__bindgen_ty_2__bindgen_ty_1,
}
#[repr(C)]
#[derive(Debug, Default, Copy, Clone)]
pub struct CUpti_ActivityNvLink3__bindgen_ty_2__bindgen_ty_1 {
    pub index: u32,
    pub domainId: u32,
}
impl Default for CUpti_ActivityNvLink3__bindgen_ty_2 {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
impl Default for CUpti_ActivityNvLink3 {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
#[repr(C)]
#[derive(Copy, Clone)]
pub struct CUpti_ActivityNvLink4 {
    pub kind: CUpti_ActivityKind,
    pub nvlinkVersion: u32,
    pub typeDev0: CUpti_DevType,
    pub typeDev1: CUpti_DevType,
    pub idDev0: CUpti_ActivityNvLink4__bindgen_ty_1,
    pub idDev1: CUpti_ActivityNvLink4__bindgen_ty_2,
    pub flag: u32,
    pub physicalNvLinkCount: u32,
    pub portDev0: [i8; 32usize],
    pub portDev1: [i8; 32usize],
    pub bandwidth: u64,
    pub nvswitchConnected: u8,
    pub pad: [u8; 7usize],
}
#[repr(C)]
#[derive(Copy, Clone)]
pub union CUpti_ActivityNvLink4__bindgen_ty_1 {
    pub uuidDev: CUuuid,
    pub npu: CUpti_ActivityNvLink4__bindgen_ty_1__bindgen_ty_1,
}
#[repr(C)]
#[derive(Debug, Default, Copy, Clone)]
pub struct CUpti_ActivityNvLink4__bindgen_ty_1__bindgen_ty_1 {
    pub index: u32,
    pub domainId: u32,
}
impl Default for CUpti_ActivityNvLink4__bindgen_ty_1 {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
#[repr(C)]
#[derive(Copy, Clone)]
pub union CUpti_ActivityNvLink4__bindgen_ty_2 {
    pub uuidDev: CUuuid,
    pub npu: CUpti_ActivityNvLink4__bindgen_ty_2__bindgen_ty_1,
}
#[repr(C)]
#[derive(Debug, Default, Copy, Clone)]
pub struct CUpti_ActivityNvLink4__bindgen_ty_2__bindgen_ty_1 {
    pub index: u32,
    pub domainId: u32,
}
impl Default for CUpti_ActivityNvLink4__bindgen_ty_2 {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
impl Default for CUpti_ActivityNvLink4 {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_ActivityGraphTrace {
    pub kind: CUpti_ActivityKind,
    pub correlationId: u32,
    pub start: u64,
    pub end: u64,
    pub deviceId: u32,
    pub graphId: u32,
    pub contextId: u32,
    pub streamId: u32,
    pub reserved: *mut ::std::os::raw::c_void,
}
impl Default for CUpti_ActivityGraphTrace {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
#[repr(C)]
#[repr(align(8))]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_ActivityContext {
    pub kind: CUpti_ActivityKind,
    pub contextId: u32,
    pub deviceId: u32,
    pub computeApiKind: u16,
    pub nullStreamId: u16,
}
impl Default for CUpti_ActivityContext {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
#[repr(C)]
#[repr(align(8))]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_ActivityContext2 {
    pub kind: CUpti_ActivityKind,
    pub contextId: u32,
    pub deviceId: u32,
    pub computeApiKind: u16,
    pub nullStreamId: u16,
    pub parentContextId: u32,
    pub isGreenContext: u8,
    pub padding: u8,
    pub numMultiprocessors: u16,
}
impl Default for CUpti_ActivityContext2 {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
#[repr(C)]
#[repr(align(8))]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_ActivityContext3 {
    pub kind: CUpti_ActivityKind,
    pub contextId: u32,
    pub deviceId: u32,
    pub computeApiKind: u16,
    pub nullStreamId: u16,
    pub parentContextId: u32,
    pub isGreenContext: u8,
    pub padding: u8,
    pub numMultiprocessors: u16,
    pub cigMode: CUpti_ContextCigMode,
    pub padding2: u32,
}
impl Default for CUpti_ActivityContext3 {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_ActivityJit {
    pub kind: CUpti_ActivityKind,
    pub jitEntryType: CUpti_ActivityJitEntryType,
    pub jitOperationType: CUpti_ActivityJitOperationType,
    pub deviceId: u32,
    pub start: u64,
    pub end: u64,
    pub correlationId: u32,
    pub padding: u32,
    pub jitOperationCorrelationId: u64,
    pub cacheSize: u64,
    pub cachePath: *const ::std::os::raw::c_char,
}
impl Default for CUpti_ActivityJit {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
#[repr(C)]
#[repr(align(8))]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_ActivityCudaEvent {
    pub kind: CUpti_ActivityKind,
    pub correlationId: u32,
    pub contextId: u32,
    pub streamId: u32,
    pub eventId: u32,
    pub pad: u32,
}
impl Default for CUpti_ActivityCudaEvent {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_ActivitySynchronization {
    pub kind: CUpti_ActivityKind,
    pub type_: CUpti_ActivitySynchronizationType,
    pub start: u64,
    pub end: u64,
    pub correlationId: u32,
    pub contextId: u32,
    pub streamId: u32,
    pub cudaEventId: u32,
}
impl Default for CUpti_ActivitySynchronization {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_ActivityMemcpy5 {
    pub kind: CUpti_ActivityKind,
    pub copyKind: u8,
    pub srcKind: u8,
    pub dstKind: u8,
    pub flags: u8,
    pub bytes: u64,
    pub start: u64,
    pub end: u64,
    pub deviceId: u32,
    pub contextId: u32,
    pub streamId: u32,
    pub correlationId: u32,
    pub runtimeCorrelationId: u32,
    pub pad: u32,
    pub reserved0: *mut ::std::os::raw::c_void,
    pub graphNodeId: u64,
    pub graphId: u32,
    pub channelID: u32,
    pub channelType: CUpti_ChannelType,
    pub pad2: u32,
}
impl Default for CUpti_ActivityMemcpy5 {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_ActivityMemcpy6 {
    pub kind: CUpti_ActivityKind,
    pub copyKind: u8,
    pub srcKind: u8,
    pub dstKind: u8,
    pub flags: u8,
    pub bytes: u64,
    pub start: u64,
    pub end: u64,
    pub deviceId: u32,
    pub contextId: u32,
    pub streamId: u32,
    pub correlationId: u32,
    pub runtimeCorrelationId: u32,
    pub pad: u32,
    pub reserved0: *mut ::std::os::raw::c_void,
    pub graphNodeId: u64,
    pub graphId: u32,
    pub channelID: u32,
    pub channelType: CUpti_ChannelType,
    pub isDeviceLaunched: u8,
    pub pad2: [u8; 3usize],
    pub copyCount: u64,
}
impl Default for CUpti_ActivityMemcpy6 {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
#[repr(C)]
#[derive(Copy, Clone)]
pub struct CUpti_ActivityMarkerData {
    pub kind: CUpti_ActivityKind,
    pub flags: CUpti_ActivityFlag,
    pub id: u32,
    pub payloadKind: CUpti_MetricValueKind,
    pub payload: CUpti_MetricValue,
    pub color: u32,
    pub category: u32,
}
impl Default for CUpti_ActivityMarkerData {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
#[repr(C)]
#[repr(align(8))]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_ActivityGreenContext {
    pub kind: CUpti_ActivityKind,
    pub contextId: u32,
    pub parentContextId: u32,
    pub deviceId: u32,
    pub numTpcs: u32,
    pub numMultiprocessors: u16,
    pub logicalTpcMaskSize: u8,
    pub padding: u8,
    pub logicalTpcMask: [u32; 32usize],
}
impl Default for CUpti_ActivityGreenContext {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_ActivityGreenContext2 {
    pub kind: CUpti_ActivityKind,
    pub contextId: u32,
    pub parentContextId: u32,
    pub deviceId: u32,
    pub numTpcs: u32,
    pub numMultiprocessors: u16,
    pub logicalTpcMaskSize: u8,
    pub padding: u8,
    pub logicalTpcMask: [u32; 32usize],
    pub workqueueResourceId: u64,
    pub workqueueConcurrencyLimit: u32,
    pub workqueueSharingScope: u32,
}
impl Default for CUpti_ActivityGreenContext2 {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
pub const CUPTI_DRIVER_TRACE_CBID_INVALID: CUpti_driver_api_trace_cbid_enum = 0;
pub const CUPTI_DRIVER_TRACE_CBID_cuInit: CUpti_driver_api_trace_cbid_enum = 1;
pub const CUPTI_DRIVER_TRACE_CBID_cuDriverGetVersion: CUpti_driver_api_trace_cbid_enum = 2;
pub const CUPTI_DRIVER_TRACE_CBID_cuDeviceGet: CUpti_driver_api_trace_cbid_enum = 3;
pub const CUPTI_DRIVER_TRACE_CBID_cuDeviceGetCount: CUpti_driver_api_trace_cbid_enum = 4;
pub const CUPTI_DRIVER_TRACE_CBID_cuDeviceGetName: CUpti_driver_api_trace_cbid_enum = 5;
pub const CUPTI_DRIVER_TRACE_CBID_cuDeviceComputeCapability: CUpti_driver_api_trace_cbid_enum = 6;
pub const CUPTI_DRIVER_TRACE_CBID_cuDeviceTotalMem: CUpti_driver_api_trace_cbid_enum = 7;
pub const CUPTI_DRIVER_TRACE_CBID_cuDeviceGetProperties: CUpti_driver_api_trace_cbid_enum = 8;
pub const CUPTI_DRIVER_TRACE_CBID_cuDeviceGetAttribute: CUpti_driver_api_trace_cbid_enum = 9;
pub const CUPTI_DRIVER_TRACE_CBID_cuCtxCreate: CUpti_driver_api_trace_cbid_enum = 10;
pub const CUPTI_DRIVER_TRACE_CBID_cuCtxDestroy: CUpti_driver_api_trace_cbid_enum = 11;
pub const CUPTI_DRIVER_TRACE_CBID_cuCtxAttach: CUpti_driver_api_trace_cbid_enum = 12;
pub const CUPTI_DRIVER_TRACE_CBID_cuCtxDetach: CUpti_driver_api_trace_cbid_enum = 13;
pub const CUPTI_DRIVER_TRACE_CBID_cuCtxPushCurrent: CUpti_driver_api_trace_cbid_enum = 14;
pub const CUPTI_DRIVER_TRACE_CBID_cuCtxPopCurrent: CUpti_driver_api_trace_cbid_enum = 15;
pub const CUPTI_DRIVER_TRACE_CBID_cuCtxGetDevice: CUpti_driver_api_trace_cbid_enum = 16;
pub const CUPTI_DRIVER_TRACE_CBID_cuCtxSynchronize: CUpti_driver_api_trace_cbid_enum = 17;
pub const CUPTI_DRIVER_TRACE_CBID_cuModuleLoad: CUpti_driver_api_trace_cbid_enum = 18;
pub const CUPTI_DRIVER_TRACE_CBID_cuModuleLoadData: CUpti_driver_api_trace_cbid_enum = 19;
pub const CUPTI_DRIVER_TRACE_CBID_cuModuleLoadDataEx: CUpti_driver_api_trace_cbid_enum = 20;
pub const CUPTI_DRIVER_TRACE_CBID_cuModuleLoadFatBinary: CUpti_driver_api_trace_cbid_enum = 21;
pub const CUPTI_DRIVER_TRACE_CBID_cuModuleUnload: CUpti_driver_api_trace_cbid_enum = 22;
pub const CUPTI_DRIVER_TRACE_CBID_cuModuleGetFunction: CUpti_driver_api_trace_cbid_enum = 23;
pub const CUPTI_DRIVER_TRACE_CBID_cuModuleGetGlobal: CUpti_driver_api_trace_cbid_enum = 24;
pub const CUPTI_DRIVER_TRACE_CBID_cu64ModuleGetGlobal: CUpti_driver_api_trace_cbid_enum = 25;
pub const CUPTI_DRIVER_TRACE_CBID_cuModuleGetTexRef: CUpti_driver_api_trace_cbid_enum = 26;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemGetInfo: CUpti_driver_api_trace_cbid_enum = 27;
pub const CUPTI_DRIVER_TRACE_CBID_cu64MemGetInfo: CUpti_driver_api_trace_cbid_enum = 28;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemAlloc: CUpti_driver_api_trace_cbid_enum = 29;
pub const CUPTI_DRIVER_TRACE_CBID_cu64MemAlloc: CUpti_driver_api_trace_cbid_enum = 30;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemAllocPitch: CUpti_driver_api_trace_cbid_enum = 31;
pub const CUPTI_DRIVER_TRACE_CBID_cu64MemAllocPitch: CUpti_driver_api_trace_cbid_enum = 32;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemFree: CUpti_driver_api_trace_cbid_enum = 33;
pub const CUPTI_DRIVER_TRACE_CBID_cu64MemFree: CUpti_driver_api_trace_cbid_enum = 34;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemGetAddressRange: CUpti_driver_api_trace_cbid_enum = 35;
pub const CUPTI_DRIVER_TRACE_CBID_cu64MemGetAddressRange: CUpti_driver_api_trace_cbid_enum = 36;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemAllocHost: CUpti_driver_api_trace_cbid_enum = 37;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemFreeHost: CUpti_driver_api_trace_cbid_enum = 38;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemHostAlloc: CUpti_driver_api_trace_cbid_enum = 39;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemHostGetDevicePointer: CUpti_driver_api_trace_cbid_enum = 40;
pub const CUPTI_DRIVER_TRACE_CBID_cu64MemHostGetDevicePointer: CUpti_driver_api_trace_cbid_enum =
    41;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemHostGetFlags: CUpti_driver_api_trace_cbid_enum = 42;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemcpyHtoD: CUpti_driver_api_trace_cbid_enum = 43;
pub const CUPTI_DRIVER_TRACE_CBID_cu64MemcpyHtoD: CUpti_driver_api_trace_cbid_enum = 44;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemcpyDtoH: CUpti_driver_api_trace_cbid_enum = 45;
pub const CUPTI_DRIVER_TRACE_CBID_cu64MemcpyDtoH: CUpti_driver_api_trace_cbid_enum = 46;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemcpyDtoD: CUpti_driver_api_trace_cbid_enum = 47;
pub const CUPTI_DRIVER_TRACE_CBID_cu64MemcpyDtoD: CUpti_driver_api_trace_cbid_enum = 48;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemcpyDtoA: CUpti_driver_api_trace_cbid_enum = 49;
pub const CUPTI_DRIVER_TRACE_CBID_cu64MemcpyDtoA: CUpti_driver_api_trace_cbid_enum = 50;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemcpyAtoD: CUpti_driver_api_trace_cbid_enum = 51;
pub const CUPTI_DRIVER_TRACE_CBID_cu64MemcpyAtoD: CUpti_driver_api_trace_cbid_enum = 52;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemcpyHtoA: CUpti_driver_api_trace_cbid_enum = 53;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemcpyAtoH: CUpti_driver_api_trace_cbid_enum = 54;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemcpyAtoA: CUpti_driver_api_trace_cbid_enum = 55;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemcpy2D: CUpti_driver_api_trace_cbid_enum = 56;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemcpy2DUnaligned: CUpti_driver_api_trace_cbid_enum = 57;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemcpy3D: CUpti_driver_api_trace_cbid_enum = 58;
pub const CUPTI_DRIVER_TRACE_CBID_cu64Memcpy3D: CUpti_driver_api_trace_cbid_enum = 59;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemcpyHtoDAsync: CUpti_driver_api_trace_cbid_enum = 60;
pub const CUPTI_DRIVER_TRACE_CBID_cu64MemcpyHtoDAsync: CUpti_driver_api_trace_cbid_enum = 61;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemcpyDtoHAsync: CUpti_driver_api_trace_cbid_enum = 62;
pub const CUPTI_DRIVER_TRACE_CBID_cu64MemcpyDtoHAsync: CUpti_driver_api_trace_cbid_enum = 63;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemcpyDtoDAsync: CUpti_driver_api_trace_cbid_enum = 64;
pub const CUPTI_DRIVER_TRACE_CBID_cu64MemcpyDtoDAsync: CUpti_driver_api_trace_cbid_enum = 65;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemcpyHtoAAsync: CUpti_driver_api_trace_cbid_enum = 66;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemcpyAtoHAsync: CUpti_driver_api_trace_cbid_enum = 67;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemcpy2DAsync: CUpti_driver_api_trace_cbid_enum = 68;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemcpy3DAsync: CUpti_driver_api_trace_cbid_enum = 69;
pub const CUPTI_DRIVER_TRACE_CBID_cu64Memcpy3DAsync: CUpti_driver_api_trace_cbid_enum = 70;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemsetD8: CUpti_driver_api_trace_cbid_enum = 71;
pub const CUPTI_DRIVER_TRACE_CBID_cu64MemsetD8: CUpti_driver_api_trace_cbid_enum = 72;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemsetD16: CUpti_driver_api_trace_cbid_enum = 73;
pub const CUPTI_DRIVER_TRACE_CBID_cu64MemsetD16: CUpti_driver_api_trace_cbid_enum = 74;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemsetD32: CUpti_driver_api_trace_cbid_enum = 75;
pub const CUPTI_DRIVER_TRACE_CBID_cu64MemsetD32: CUpti_driver_api_trace_cbid_enum = 76;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemsetD2D8: CUpti_driver_api_trace_cbid_enum = 77;
pub const CUPTI_DRIVER_TRACE_CBID_cu64MemsetD2D8: CUpti_driver_api_trace_cbid_enum = 78;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemsetD2D16: CUpti_driver_api_trace_cbid_enum = 79;
pub const CUPTI_DRIVER_TRACE_CBID_cu64MemsetD2D16: CUpti_driver_api_trace_cbid_enum = 80;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemsetD2D32: CUpti_driver_api_trace_cbid_enum = 81;
pub const CUPTI_DRIVER_TRACE_CBID_cu64MemsetD2D32: CUpti_driver_api_trace_cbid_enum = 82;
pub const CUPTI_DRIVER_TRACE_CBID_cuFuncSetBlockShape: CUpti_driver_api_trace_cbid_enum = 83;
pub const CUPTI_DRIVER_TRACE_CBID_cuFuncSetSharedSize: CUpti_driver_api_trace_cbid_enum = 84;
pub const CUPTI_DRIVER_TRACE_CBID_cuFuncGetAttribute: CUpti_driver_api_trace_cbid_enum = 85;
pub const CUPTI_DRIVER_TRACE_CBID_cuFuncSetCacheConfig: CUpti_driver_api_trace_cbid_enum = 86;
pub const CUPTI_DRIVER_TRACE_CBID_cuArrayCreate: CUpti_driver_api_trace_cbid_enum = 87;
pub const CUPTI_DRIVER_TRACE_CBID_cuArrayGetDescriptor: CUpti_driver_api_trace_cbid_enum = 88;
pub const CUPTI_DRIVER_TRACE_CBID_cuArrayDestroy: CUpti_driver_api_trace_cbid_enum = 89;
pub const CUPTI_DRIVER_TRACE_CBID_cuArray3DCreate: CUpti_driver_api_trace_cbid_enum = 90;
pub const CUPTI_DRIVER_TRACE_CBID_cuArray3DGetDescriptor: CUpti_driver_api_trace_cbid_enum = 91;
pub const CUPTI_DRIVER_TRACE_CBID_cuTexRefCreate: CUpti_driver_api_trace_cbid_enum = 92;
pub const CUPTI_DRIVER_TRACE_CBID_cuTexRefDestroy: CUpti_driver_api_trace_cbid_enum = 93;
pub const CUPTI_DRIVER_TRACE_CBID_cuTexRefSetArray: CUpti_driver_api_trace_cbid_enum = 94;
pub const CUPTI_DRIVER_TRACE_CBID_cuTexRefSetAddress: CUpti_driver_api_trace_cbid_enum = 95;
pub const CUPTI_DRIVER_TRACE_CBID_cu64TexRefSetAddress: CUpti_driver_api_trace_cbid_enum = 96;
pub const CUPTI_DRIVER_TRACE_CBID_cuTexRefSetAddress2D: CUpti_driver_api_trace_cbid_enum = 97;
pub const CUPTI_DRIVER_TRACE_CBID_cu64TexRefSetAddress2D: CUpti_driver_api_trace_cbid_enum = 98;
pub const CUPTI_DRIVER_TRACE_CBID_cuTexRefSetFormat: CUpti_driver_api_trace_cbid_enum = 99;
pub const CUPTI_DRIVER_TRACE_CBID_cuTexRefSetAddressMode: CUpti_driver_api_trace_cbid_enum = 100;
pub const CUPTI_DRIVER_TRACE_CBID_cuTexRefSetFilterMode: CUpti_driver_api_trace_cbid_enum = 101;
pub const CUPTI_DRIVER_TRACE_CBID_cuTexRefSetFlags: CUpti_driver_api_trace_cbid_enum = 102;
pub const CUPTI_DRIVER_TRACE_CBID_cuTexRefGetAddress: CUpti_driver_api_trace_cbid_enum = 103;
pub const CUPTI_DRIVER_TRACE_CBID_cu64TexRefGetAddress: CUpti_driver_api_trace_cbid_enum = 104;
pub const CUPTI_DRIVER_TRACE_CBID_cuTexRefGetArray: CUpti_driver_api_trace_cbid_enum = 105;
pub const CUPTI_DRIVER_TRACE_CBID_cuTexRefGetAddressMode: CUpti_driver_api_trace_cbid_enum = 106;
pub const CUPTI_DRIVER_TRACE_CBID_cuTexRefGetFilterMode: CUpti_driver_api_trace_cbid_enum = 107;
pub const CUPTI_DRIVER_TRACE_CBID_cuTexRefGetFormat: CUpti_driver_api_trace_cbid_enum = 108;
pub const CUPTI_DRIVER_TRACE_CBID_cuTexRefGetFlags: CUpti_driver_api_trace_cbid_enum = 109;
pub const CUPTI_DRIVER_TRACE_CBID_cuParamSetSize: CUpti_driver_api_trace_cbid_enum = 110;
pub const CUPTI_DRIVER_TRACE_CBID_cuParamSeti: CUpti_driver_api_trace_cbid_enum = 111;
pub const CUPTI_DRIVER_TRACE_CBID_cuParamSetf: CUpti_driver_api_trace_cbid_enum = 112;
pub const CUPTI_DRIVER_TRACE_CBID_cuParamSetv: CUpti_driver_api_trace_cbid_enum = 113;
pub const CUPTI_DRIVER_TRACE_CBID_cuParamSetTexRef: CUpti_driver_api_trace_cbid_enum = 114;
pub const CUPTI_DRIVER_TRACE_CBID_cuLaunch: CUpti_driver_api_trace_cbid_enum = 115;
pub const CUPTI_DRIVER_TRACE_CBID_cuLaunchGrid: CUpti_driver_api_trace_cbid_enum = 116;
pub const CUPTI_DRIVER_TRACE_CBID_cuLaunchGridAsync: CUpti_driver_api_trace_cbid_enum = 117;
pub const CUPTI_DRIVER_TRACE_CBID_cuEventCreate: CUpti_driver_api_trace_cbid_enum = 118;
pub const CUPTI_DRIVER_TRACE_CBID_cuEventRecord: CUpti_driver_api_trace_cbid_enum = 119;
pub const CUPTI_DRIVER_TRACE_CBID_cuEventQuery: CUpti_driver_api_trace_cbid_enum = 120;
pub const CUPTI_DRIVER_TRACE_CBID_cuEventSynchronize: CUpti_driver_api_trace_cbid_enum = 121;
pub const CUPTI_DRIVER_TRACE_CBID_cuEventDestroy: CUpti_driver_api_trace_cbid_enum = 122;
pub const CUPTI_DRIVER_TRACE_CBID_cuEventElapsedTime: CUpti_driver_api_trace_cbid_enum = 123;
pub const CUPTI_DRIVER_TRACE_CBID_cuStreamCreate: CUpti_driver_api_trace_cbid_enum = 124;
pub const CUPTI_DRIVER_TRACE_CBID_cuStreamQuery: CUpti_driver_api_trace_cbid_enum = 125;
pub const CUPTI_DRIVER_TRACE_CBID_cuStreamSynchronize: CUpti_driver_api_trace_cbid_enum = 126;
pub const CUPTI_DRIVER_TRACE_CBID_cuStreamDestroy: CUpti_driver_api_trace_cbid_enum = 127;
pub const CUPTI_DRIVER_TRACE_CBID_cuGraphicsUnregisterResource: CUpti_driver_api_trace_cbid_enum =
    128;
pub const CUPTI_DRIVER_TRACE_CBID_cuGraphicsSubResourceGetMappedArray:
    CUpti_driver_api_trace_cbid_enum = 129;
pub const CUPTI_DRIVER_TRACE_CBID_cuGraphicsResourceGetMappedPointer:
    CUpti_driver_api_trace_cbid_enum = 130;
pub const CUPTI_DRIVER_TRACE_CBID_cu64GraphicsResourceGetMappedPointer:
    CUpti_driver_api_trace_cbid_enum = 131;
pub const CUPTI_DRIVER_TRACE_CBID_cuGraphicsResourceSetMapFlags: CUpti_driver_api_trace_cbid_enum =
    132;
pub const CUPTI_DRIVER_TRACE_CBID_cuGraphicsMapResources: CUpti_driver_api_trace_cbid_enum = 133;
pub const CUPTI_DRIVER_TRACE_CBID_cuGraphicsUnmapResources: CUpti_driver_api_trace_cbid_enum = 134;
pub const CUPTI_DRIVER_TRACE_CBID_cuGetExportTable: CUpti_driver_api_trace_cbid_enum = 135;
pub const CUPTI_DRIVER_TRACE_CBID_cuCtxSetLimit: CUpti_driver_api_trace_cbid_enum = 136;
pub const CUPTI_DRIVER_TRACE_CBID_cuCtxGetLimit: CUpti_driver_api_trace_cbid_enum = 137;
pub const CUPTI_DRIVER_TRACE_CBID_cuD3D10GetDevice: CUpti_driver_api_trace_cbid_enum = 138;
pub const CUPTI_DRIVER_TRACE_CBID_cuD3D10CtxCreate: CUpti_driver_api_trace_cbid_enum = 139;
pub const CUPTI_DRIVER_TRACE_CBID_cuGraphicsD3D10RegisterResource:
    CUpti_driver_api_trace_cbid_enum = 140;
pub const CUPTI_DRIVER_TRACE_CBID_cuD3D10RegisterResource: CUpti_driver_api_trace_cbid_enum = 141;
pub const CUPTI_DRIVER_TRACE_CBID_cuD3D10UnregisterResource: CUpti_driver_api_trace_cbid_enum = 142;
pub const CUPTI_DRIVER_TRACE_CBID_cuD3D10MapResources: CUpti_driver_api_trace_cbid_enum = 143;
pub const CUPTI_DRIVER_TRACE_CBID_cuD3D10UnmapResources: CUpti_driver_api_trace_cbid_enum = 144;
pub const CUPTI_DRIVER_TRACE_CBID_cuD3D10ResourceSetMapFlags: CUpti_driver_api_trace_cbid_enum =
    145;
pub const CUPTI_DRIVER_TRACE_CBID_cuD3D10ResourceGetMappedArray: CUpti_driver_api_trace_cbid_enum =
    146;
pub const CUPTI_DRIVER_TRACE_CBID_cuD3D10ResourceGetMappedPointer:
    CUpti_driver_api_trace_cbid_enum = 147;
pub const CUPTI_DRIVER_TRACE_CBID_cuD3D10ResourceGetMappedSize: CUpti_driver_api_trace_cbid_enum =
    148;
pub const CUPTI_DRIVER_TRACE_CBID_cuD3D10ResourceGetMappedPitch: CUpti_driver_api_trace_cbid_enum =
    149;
pub const CUPTI_DRIVER_TRACE_CBID_cuD3D10ResourceGetSurfaceDimensions:
    CUpti_driver_api_trace_cbid_enum = 150;
pub const CUPTI_DRIVER_TRACE_CBID_cuD3D11GetDevice: CUpti_driver_api_trace_cbid_enum = 151;
pub const CUPTI_DRIVER_TRACE_CBID_cuD3D11CtxCreate: CUpti_driver_api_trace_cbid_enum = 152;
pub const CUPTI_DRIVER_TRACE_CBID_cuGraphicsD3D11RegisterResource:
    CUpti_driver_api_trace_cbid_enum = 153;
pub const CUPTI_DRIVER_TRACE_CBID_cuD3D9GetDevice: CUpti_driver_api_trace_cbid_enum = 154;
pub const CUPTI_DRIVER_TRACE_CBID_cuD3D9CtxCreate: CUpti_driver_api_trace_cbid_enum = 155;
pub const CUPTI_DRIVER_TRACE_CBID_cuGraphicsD3D9RegisterResource: CUpti_driver_api_trace_cbid_enum =
    156;
pub const CUPTI_DRIVER_TRACE_CBID_cuD3D9GetDirect3DDevice: CUpti_driver_api_trace_cbid_enum = 157;
pub const CUPTI_DRIVER_TRACE_CBID_cuD3D9RegisterResource: CUpti_driver_api_trace_cbid_enum = 158;
pub const CUPTI_DRIVER_TRACE_CBID_cuD3D9UnregisterResource: CUpti_driver_api_trace_cbid_enum = 159;
pub const CUPTI_DRIVER_TRACE_CBID_cuD3D9MapResources: CUpti_driver_api_trace_cbid_enum = 160;
pub const CUPTI_DRIVER_TRACE_CBID_cuD3D9UnmapResources: CUpti_driver_api_trace_cbid_enum = 161;
pub const CUPTI_DRIVER_TRACE_CBID_cuD3D9ResourceSetMapFlags: CUpti_driver_api_trace_cbid_enum = 162;
pub const CUPTI_DRIVER_TRACE_CBID_cuD3D9ResourceGetSurfaceDimensions:
    CUpti_driver_api_trace_cbid_enum = 163;
pub const CUPTI_DRIVER_TRACE_CBID_cuD3D9ResourceGetMappedArray: CUpti_driver_api_trace_cbid_enum =
    164;
pub const CUPTI_DRIVER_TRACE_CBID_cuD3D9ResourceGetMappedPointer: CUpti_driver_api_trace_cbid_enum =
    165;
pub const CUPTI_DRIVER_TRACE_CBID_cuD3D9ResourceGetMappedSize: CUpti_driver_api_trace_cbid_enum =
    166;
pub const CUPTI_DRIVER_TRACE_CBID_cuD3D9ResourceGetMappedPitch: CUpti_driver_api_trace_cbid_enum =
    167;
pub const CUPTI_DRIVER_TRACE_CBID_cuD3D9Begin: CUpti_driver_api_trace_cbid_enum = 168;
pub const CUPTI_DRIVER_TRACE_CBID_cuD3D9End: CUpti_driver_api_trace_cbid_enum = 169;
pub const CUPTI_DRIVER_TRACE_CBID_cuD3D9RegisterVertexBuffer: CUpti_driver_api_trace_cbid_enum =
    170;
pub const CUPTI_DRIVER_TRACE_CBID_cuD3D9MapVertexBuffer: CUpti_driver_api_trace_cbid_enum = 171;
pub const CUPTI_DRIVER_TRACE_CBID_cuD3D9UnmapVertexBuffer: CUpti_driver_api_trace_cbid_enum = 172;
pub const CUPTI_DRIVER_TRACE_CBID_cuD3D9UnregisterVertexBuffer: CUpti_driver_api_trace_cbid_enum =
    173;
pub const CUPTI_DRIVER_TRACE_CBID_cuGLCtxCreate: CUpti_driver_api_trace_cbid_enum = 174;
pub const CUPTI_DRIVER_TRACE_CBID_cuGraphicsGLRegisterBuffer: CUpti_driver_api_trace_cbid_enum =
    175;
pub const CUPTI_DRIVER_TRACE_CBID_cuGraphicsGLRegisterImage: CUpti_driver_api_trace_cbid_enum = 176;
pub const CUPTI_DRIVER_TRACE_CBID_cuWGLGetDevice: CUpti_driver_api_trace_cbid_enum = 177;
pub const CUPTI_DRIVER_TRACE_CBID_cuGLInit: CUpti_driver_api_trace_cbid_enum = 178;
pub const CUPTI_DRIVER_TRACE_CBID_cuGLRegisterBufferObject: CUpti_driver_api_trace_cbid_enum = 179;
pub const CUPTI_DRIVER_TRACE_CBID_cuGLMapBufferObject: CUpti_driver_api_trace_cbid_enum = 180;
pub const CUPTI_DRIVER_TRACE_CBID_cuGLUnmapBufferObject: CUpti_driver_api_trace_cbid_enum = 181;
pub const CUPTI_DRIVER_TRACE_CBID_cuGLUnregisterBufferObject: CUpti_driver_api_trace_cbid_enum =
    182;
pub const CUPTI_DRIVER_TRACE_CBID_cuGLSetBufferObjectMapFlags: CUpti_driver_api_trace_cbid_enum =
    183;
pub const CUPTI_DRIVER_TRACE_CBID_cuGLMapBufferObjectAsync: CUpti_driver_api_trace_cbid_enum = 184;
pub const CUPTI_DRIVER_TRACE_CBID_cuGLUnmapBufferObjectAsync: CUpti_driver_api_trace_cbid_enum =
    185;
pub const CUPTI_DRIVER_TRACE_CBID_cuVDPAUGetDevice: CUpti_driver_api_trace_cbid_enum = 186;
pub const CUPTI_DRIVER_TRACE_CBID_cuVDPAUCtxCreate: CUpti_driver_api_trace_cbid_enum = 187;
pub const CUPTI_DRIVER_TRACE_CBID_cuGraphicsVDPAURegisterVideoSurface:
    CUpti_driver_api_trace_cbid_enum = 188;
pub const CUPTI_DRIVER_TRACE_CBID_cuGraphicsVDPAURegisterOutputSurface:
    CUpti_driver_api_trace_cbid_enum = 189;
pub const CUPTI_DRIVER_TRACE_CBID_cuModuleGetSurfRef: CUpti_driver_api_trace_cbid_enum = 190;
pub const CUPTI_DRIVER_TRACE_CBID_cuSurfRefCreate: CUpti_driver_api_trace_cbid_enum = 191;
pub const CUPTI_DRIVER_TRACE_CBID_cuSurfRefDestroy: CUpti_driver_api_trace_cbid_enum = 192;
pub const CUPTI_DRIVER_TRACE_CBID_cuSurfRefSetFormat: CUpti_driver_api_trace_cbid_enum = 193;
pub const CUPTI_DRIVER_TRACE_CBID_cuSurfRefSetArray: CUpti_driver_api_trace_cbid_enum = 194;
pub const CUPTI_DRIVER_TRACE_CBID_cuSurfRefGetFormat: CUpti_driver_api_trace_cbid_enum = 195;
pub const CUPTI_DRIVER_TRACE_CBID_cuSurfRefGetArray: CUpti_driver_api_trace_cbid_enum = 196;
pub const CUPTI_DRIVER_TRACE_CBID_cu64DeviceTotalMem: CUpti_driver_api_trace_cbid_enum = 197;
pub const CUPTI_DRIVER_TRACE_CBID_cu64D3D10ResourceGetMappedPointer:
    CUpti_driver_api_trace_cbid_enum = 198;
pub const CUPTI_DRIVER_TRACE_CBID_cu64D3D10ResourceGetMappedSize: CUpti_driver_api_trace_cbid_enum =
    199;
pub const CUPTI_DRIVER_TRACE_CBID_cu64D3D10ResourceGetMappedPitch:
    CUpti_driver_api_trace_cbid_enum = 200;
pub const CUPTI_DRIVER_TRACE_CBID_cu64D3D10ResourceGetSurfaceDimensions:
    CUpti_driver_api_trace_cbid_enum = 201;
pub const CUPTI_DRIVER_TRACE_CBID_cu64D3D9ResourceGetSurfaceDimensions:
    CUpti_driver_api_trace_cbid_enum = 202;
pub const CUPTI_DRIVER_TRACE_CBID_cu64D3D9ResourceGetMappedPointer:
    CUpti_driver_api_trace_cbid_enum = 203;
pub const CUPTI_DRIVER_TRACE_CBID_cu64D3D9ResourceGetMappedSize: CUpti_driver_api_trace_cbid_enum =
    204;
pub const CUPTI_DRIVER_TRACE_CBID_cu64D3D9ResourceGetMappedPitch: CUpti_driver_api_trace_cbid_enum =
    205;
pub const CUPTI_DRIVER_TRACE_CBID_cu64D3D9MapVertexBuffer: CUpti_driver_api_trace_cbid_enum = 206;
pub const CUPTI_DRIVER_TRACE_CBID_cu64GLMapBufferObject: CUpti_driver_api_trace_cbid_enum = 207;
pub const CUPTI_DRIVER_TRACE_CBID_cu64GLMapBufferObjectAsync: CUpti_driver_api_trace_cbid_enum =
    208;
pub const CUPTI_DRIVER_TRACE_CBID_cuD3D11GetDevices: CUpti_driver_api_trace_cbid_enum = 209;
pub const CUPTI_DRIVER_TRACE_CBID_cuD3D11CtxCreateOnDevice: CUpti_driver_api_trace_cbid_enum = 210;
pub const CUPTI_DRIVER_TRACE_CBID_cuD3D10GetDevices: CUpti_driver_api_trace_cbid_enum = 211;
pub const CUPTI_DRIVER_TRACE_CBID_cuD3D10CtxCreateOnDevice: CUpti_driver_api_trace_cbid_enum = 212;
pub const CUPTI_DRIVER_TRACE_CBID_cuD3D9GetDevices: CUpti_driver_api_trace_cbid_enum = 213;
pub const CUPTI_DRIVER_TRACE_CBID_cuD3D9CtxCreateOnDevice: CUpti_driver_api_trace_cbid_enum = 214;
pub const CUPTI_DRIVER_TRACE_CBID_cu64MemHostAlloc: CUpti_driver_api_trace_cbid_enum = 215;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemsetD8Async: CUpti_driver_api_trace_cbid_enum = 216;
pub const CUPTI_DRIVER_TRACE_CBID_cu64MemsetD8Async: CUpti_driver_api_trace_cbid_enum = 217;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemsetD16Async: CUpti_driver_api_trace_cbid_enum = 218;
pub const CUPTI_DRIVER_TRACE_CBID_cu64MemsetD16Async: CUpti_driver_api_trace_cbid_enum = 219;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemsetD32Async: CUpti_driver_api_trace_cbid_enum = 220;
pub const CUPTI_DRIVER_TRACE_CBID_cu64MemsetD32Async: CUpti_driver_api_trace_cbid_enum = 221;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemsetD2D8Async: CUpti_driver_api_trace_cbid_enum = 222;
pub const CUPTI_DRIVER_TRACE_CBID_cu64MemsetD2D8Async: CUpti_driver_api_trace_cbid_enum = 223;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemsetD2D16Async: CUpti_driver_api_trace_cbid_enum = 224;
pub const CUPTI_DRIVER_TRACE_CBID_cu64MemsetD2D16Async: CUpti_driver_api_trace_cbid_enum = 225;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemsetD2D32Async: CUpti_driver_api_trace_cbid_enum = 226;
pub const CUPTI_DRIVER_TRACE_CBID_cu64MemsetD2D32Async: CUpti_driver_api_trace_cbid_enum = 227;
pub const CUPTI_DRIVER_TRACE_CBID_cu64ArrayCreate: CUpti_driver_api_trace_cbid_enum = 228;
pub const CUPTI_DRIVER_TRACE_CBID_cu64ArrayGetDescriptor: CUpti_driver_api_trace_cbid_enum = 229;
pub const CUPTI_DRIVER_TRACE_CBID_cu64Array3DCreate: CUpti_driver_api_trace_cbid_enum = 230;
pub const CUPTI_DRIVER_TRACE_CBID_cu64Array3DGetDescriptor: CUpti_driver_api_trace_cbid_enum = 231;
pub const CUPTI_DRIVER_TRACE_CBID_cu64Memcpy2D: CUpti_driver_api_trace_cbid_enum = 232;
pub const CUPTI_DRIVER_TRACE_CBID_cu64Memcpy2DUnaligned: CUpti_driver_api_trace_cbid_enum = 233;
pub const CUPTI_DRIVER_TRACE_CBID_cu64Memcpy2DAsync: CUpti_driver_api_trace_cbid_enum = 234;
pub const CUPTI_DRIVER_TRACE_CBID_cuCtxCreate_v2: CUpti_driver_api_trace_cbid_enum = 235;
pub const CUPTI_DRIVER_TRACE_CBID_cuD3D10CtxCreate_v2: CUpti_driver_api_trace_cbid_enum = 236;
pub const CUPTI_DRIVER_TRACE_CBID_cuD3D11CtxCreate_v2: CUpti_driver_api_trace_cbid_enum = 237;
pub const CUPTI_DRIVER_TRACE_CBID_cuD3D9CtxCreate_v2: CUpti_driver_api_trace_cbid_enum = 238;
pub const CUPTI_DRIVER_TRACE_CBID_cuGLCtxCreate_v2: CUpti_driver_api_trace_cbid_enum = 239;
pub const CUPTI_DRIVER_TRACE_CBID_cuVDPAUCtxCreate_v2: CUpti_driver_api_trace_cbid_enum = 240;
pub const CUPTI_DRIVER_TRACE_CBID_cuModuleGetGlobal_v2: CUpti_driver_api_trace_cbid_enum = 241;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemGetInfo_v2: CUpti_driver_api_trace_cbid_enum = 242;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemAlloc_v2: CUpti_driver_api_trace_cbid_enum = 243;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemAllocPitch_v2: CUpti_driver_api_trace_cbid_enum = 244;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemFree_v2: CUpti_driver_api_trace_cbid_enum = 245;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemGetAddressRange_v2: CUpti_driver_api_trace_cbid_enum = 246;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemHostGetDevicePointer_v2: CUpti_driver_api_trace_cbid_enum =
    247;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemcpy_v2: CUpti_driver_api_trace_cbid_enum = 248;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemsetD8_v2: CUpti_driver_api_trace_cbid_enum = 249;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemsetD16_v2: CUpti_driver_api_trace_cbid_enum = 250;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemsetD32_v2: CUpti_driver_api_trace_cbid_enum = 251;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemsetD2D8_v2: CUpti_driver_api_trace_cbid_enum = 252;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemsetD2D16_v2: CUpti_driver_api_trace_cbid_enum = 253;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemsetD2D32_v2: CUpti_driver_api_trace_cbid_enum = 254;
pub const CUPTI_DRIVER_TRACE_CBID_cuTexRefSetAddress_v2: CUpti_driver_api_trace_cbid_enum = 255;
pub const CUPTI_DRIVER_TRACE_CBID_cuTexRefSetAddress2D_v2: CUpti_driver_api_trace_cbid_enum = 256;
pub const CUPTI_DRIVER_TRACE_CBID_cuTexRefGetAddress_v2: CUpti_driver_api_trace_cbid_enum = 257;
pub const CUPTI_DRIVER_TRACE_CBID_cuGraphicsResourceGetMappedPointer_v2:
    CUpti_driver_api_trace_cbid_enum = 258;
pub const CUPTI_DRIVER_TRACE_CBID_cuDeviceTotalMem_v2: CUpti_driver_api_trace_cbid_enum = 259;
pub const CUPTI_DRIVER_TRACE_CBID_cuD3D10ResourceGetMappedPointer_v2:
    CUpti_driver_api_trace_cbid_enum = 260;
pub const CUPTI_DRIVER_TRACE_CBID_cuD3D10ResourceGetMappedSize_v2:
    CUpti_driver_api_trace_cbid_enum = 261;
pub const CUPTI_DRIVER_TRACE_CBID_cuD3D10ResourceGetMappedPitch_v2:
    CUpti_driver_api_trace_cbid_enum = 262;
pub const CUPTI_DRIVER_TRACE_CBID_cuD3D10ResourceGetSurfaceDimensions_v2:
    CUpti_driver_api_trace_cbid_enum = 263;
pub const CUPTI_DRIVER_TRACE_CBID_cuD3D9ResourceGetSurfaceDimensions_v2:
    CUpti_driver_api_trace_cbid_enum = 264;
pub const CUPTI_DRIVER_TRACE_CBID_cuD3D9ResourceGetMappedPointer_v2:
    CUpti_driver_api_trace_cbid_enum = 265;
pub const CUPTI_DRIVER_TRACE_CBID_cuD3D9ResourceGetMappedSize_v2: CUpti_driver_api_trace_cbid_enum =
    266;
pub const CUPTI_DRIVER_TRACE_CBID_cuD3D9ResourceGetMappedPitch_v2:
    CUpti_driver_api_trace_cbid_enum = 267;
pub const CUPTI_DRIVER_TRACE_CBID_cuD3D9MapVertexBuffer_v2: CUpti_driver_api_trace_cbid_enum = 268;
pub const CUPTI_DRIVER_TRACE_CBID_cuGLMapBufferObject_v2: CUpti_driver_api_trace_cbid_enum = 269;
pub const CUPTI_DRIVER_TRACE_CBID_cuGLMapBufferObjectAsync_v2: CUpti_driver_api_trace_cbid_enum =
    270;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemHostAlloc_v2: CUpti_driver_api_trace_cbid_enum = 271;
pub const CUPTI_DRIVER_TRACE_CBID_cuArrayCreate_v2: CUpti_driver_api_trace_cbid_enum = 272;
pub const CUPTI_DRIVER_TRACE_CBID_cuArrayGetDescriptor_v2: CUpti_driver_api_trace_cbid_enum = 273;
pub const CUPTI_DRIVER_TRACE_CBID_cuArray3DCreate_v2: CUpti_driver_api_trace_cbid_enum = 274;
pub const CUPTI_DRIVER_TRACE_CBID_cuArray3DGetDescriptor_v2: CUpti_driver_api_trace_cbid_enum = 275;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemcpyHtoD_v2: CUpti_driver_api_trace_cbid_enum = 276;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemcpyHtoDAsync_v2: CUpti_driver_api_trace_cbid_enum = 277;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemcpyDtoH_v2: CUpti_driver_api_trace_cbid_enum = 278;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemcpyDtoHAsync_v2: CUpti_driver_api_trace_cbid_enum = 279;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemcpyDtoD_v2: CUpti_driver_api_trace_cbid_enum = 280;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemcpyDtoDAsync_v2: CUpti_driver_api_trace_cbid_enum = 281;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemcpyAtoH_v2: CUpti_driver_api_trace_cbid_enum = 282;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemcpyAtoHAsync_v2: CUpti_driver_api_trace_cbid_enum = 283;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemcpyAtoD_v2: CUpti_driver_api_trace_cbid_enum = 284;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemcpyDtoA_v2: CUpti_driver_api_trace_cbid_enum = 285;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemcpyAtoA_v2: CUpti_driver_api_trace_cbid_enum = 286;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemcpy2D_v2: CUpti_driver_api_trace_cbid_enum = 287;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemcpy2DUnaligned_v2: CUpti_driver_api_trace_cbid_enum = 288;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemcpy2DAsync_v2: CUpti_driver_api_trace_cbid_enum = 289;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemcpy3D_v2: CUpti_driver_api_trace_cbid_enum = 290;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemcpy3DAsync_v2: CUpti_driver_api_trace_cbid_enum = 291;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemcpyHtoA_v2: CUpti_driver_api_trace_cbid_enum = 292;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemcpyHtoAAsync_v2: CUpti_driver_api_trace_cbid_enum = 293;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemAllocHost_v2: CUpti_driver_api_trace_cbid_enum = 294;
pub const CUPTI_DRIVER_TRACE_CBID_cuStreamWaitEvent: CUpti_driver_api_trace_cbid_enum = 295;
pub const CUPTI_DRIVER_TRACE_CBID_cuCtxGetApiVersion: CUpti_driver_api_trace_cbid_enum = 296;
pub const CUPTI_DRIVER_TRACE_CBID_cuD3D10GetDirect3DDevice: CUpti_driver_api_trace_cbid_enum = 297;
pub const CUPTI_DRIVER_TRACE_CBID_cuD3D11GetDirect3DDevice: CUpti_driver_api_trace_cbid_enum = 298;
pub const CUPTI_DRIVER_TRACE_CBID_cuCtxGetCacheConfig: CUpti_driver_api_trace_cbid_enum = 299;
pub const CUPTI_DRIVER_TRACE_CBID_cuCtxSetCacheConfig: CUpti_driver_api_trace_cbid_enum = 300;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemHostRegister: CUpti_driver_api_trace_cbid_enum = 301;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemHostUnregister: CUpti_driver_api_trace_cbid_enum = 302;
pub const CUPTI_DRIVER_TRACE_CBID_cuCtxSetCurrent: CUpti_driver_api_trace_cbid_enum = 303;
pub const CUPTI_DRIVER_TRACE_CBID_cuCtxGetCurrent: CUpti_driver_api_trace_cbid_enum = 304;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemcpy: CUpti_driver_api_trace_cbid_enum = 305;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemcpyAsync: CUpti_driver_api_trace_cbid_enum = 306;
pub const CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel: CUpti_driver_api_trace_cbid_enum = 307;
pub const CUPTI_DRIVER_TRACE_CBID_cuProfilerStart: CUpti_driver_api_trace_cbid_enum = 308;
pub const CUPTI_DRIVER_TRACE_CBID_cuProfilerStop: CUpti_driver_api_trace_cbid_enum = 309;
pub const CUPTI_DRIVER_TRACE_CBID_cuPointerGetAttribute: CUpti_driver_api_trace_cbid_enum = 310;
pub const CUPTI_DRIVER_TRACE_CBID_cuProfilerInitialize: CUpti_driver_api_trace_cbid_enum = 311;
pub const CUPTI_DRIVER_TRACE_CBID_cuDeviceCanAccessPeer: CUpti_driver_api_trace_cbid_enum = 312;
pub const CUPTI_DRIVER_TRACE_CBID_cuCtxEnablePeerAccess: CUpti_driver_api_trace_cbid_enum = 313;
pub const CUPTI_DRIVER_TRACE_CBID_cuCtxDisablePeerAccess: CUpti_driver_api_trace_cbid_enum = 314;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemPeerRegister: CUpti_driver_api_trace_cbid_enum = 315;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemPeerUnregister: CUpti_driver_api_trace_cbid_enum = 316;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemPeerGetDevicePointer: CUpti_driver_api_trace_cbid_enum = 317;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemcpyPeer: CUpti_driver_api_trace_cbid_enum = 318;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemcpyPeerAsync: CUpti_driver_api_trace_cbid_enum = 319;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemcpy3DPeer: CUpti_driver_api_trace_cbid_enum = 320;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemcpy3DPeerAsync: CUpti_driver_api_trace_cbid_enum = 321;
pub const CUPTI_DRIVER_TRACE_CBID_cuCtxDestroy_v2: CUpti_driver_api_trace_cbid_enum = 322;
pub const CUPTI_DRIVER_TRACE_CBID_cuCtxPushCurrent_v2: CUpti_driver_api_trace_cbid_enum = 323;
pub const CUPTI_DRIVER_TRACE_CBID_cuCtxPopCurrent_v2: CUpti_driver_api_trace_cbid_enum = 324;
pub const CUPTI_DRIVER_TRACE_CBID_cuEventDestroy_v2: CUpti_driver_api_trace_cbid_enum = 325;
pub const CUPTI_DRIVER_TRACE_CBID_cuStreamDestroy_v2: CUpti_driver_api_trace_cbid_enum = 326;
pub const CUPTI_DRIVER_TRACE_CBID_cuTexRefSetAddress2D_v3: CUpti_driver_api_trace_cbid_enum = 327;
pub const CUPTI_DRIVER_TRACE_CBID_cuIpcGetMemHandle: CUpti_driver_api_trace_cbid_enum = 328;
pub const CUPTI_DRIVER_TRACE_CBID_cuIpcOpenMemHandle: CUpti_driver_api_trace_cbid_enum = 329;
pub const CUPTI_DRIVER_TRACE_CBID_cuIpcCloseMemHandle: CUpti_driver_api_trace_cbid_enum = 330;
pub const CUPTI_DRIVER_TRACE_CBID_cuDeviceGetByPCIBusId: CUpti_driver_api_trace_cbid_enum = 331;
pub const CUPTI_DRIVER_TRACE_CBID_cuDeviceGetPCIBusId: CUpti_driver_api_trace_cbid_enum = 332;
pub const CUPTI_DRIVER_TRACE_CBID_cuGLGetDevices: CUpti_driver_api_trace_cbid_enum = 333;
pub const CUPTI_DRIVER_TRACE_CBID_cuIpcGetEventHandle: CUpti_driver_api_trace_cbid_enum = 334;
pub const CUPTI_DRIVER_TRACE_CBID_cuIpcOpenEventHandle: CUpti_driver_api_trace_cbid_enum = 335;
pub const CUPTI_DRIVER_TRACE_CBID_cuCtxSetSharedMemConfig: CUpti_driver_api_trace_cbid_enum = 336;
pub const CUPTI_DRIVER_TRACE_CBID_cuCtxGetSharedMemConfig: CUpti_driver_api_trace_cbid_enum = 337;
pub const CUPTI_DRIVER_TRACE_CBID_cuFuncSetSharedMemConfig: CUpti_driver_api_trace_cbid_enum = 338;
pub const CUPTI_DRIVER_TRACE_CBID_cuTexObjectCreate: CUpti_driver_api_trace_cbid_enum = 339;
pub const CUPTI_DRIVER_TRACE_CBID_cuTexObjectDestroy: CUpti_driver_api_trace_cbid_enum = 340;
pub const CUPTI_DRIVER_TRACE_CBID_cuTexObjectGetResourceDesc: CUpti_driver_api_trace_cbid_enum =
    341;
pub const CUPTI_DRIVER_TRACE_CBID_cuTexObjectGetTextureDesc: CUpti_driver_api_trace_cbid_enum = 342;
pub const CUPTI_DRIVER_TRACE_CBID_cuSurfObjectCreate: CUpti_driver_api_trace_cbid_enum = 343;
pub const CUPTI_DRIVER_TRACE_CBID_cuSurfObjectDestroy: CUpti_driver_api_trace_cbid_enum = 344;
pub const CUPTI_DRIVER_TRACE_CBID_cuSurfObjectGetResourceDesc: CUpti_driver_api_trace_cbid_enum =
    345;
pub const CUPTI_DRIVER_TRACE_CBID_cuStreamAddCallback: CUpti_driver_api_trace_cbid_enum = 346;
pub const CUPTI_DRIVER_TRACE_CBID_cuMipmappedArrayCreate: CUpti_driver_api_trace_cbid_enum = 347;
pub const CUPTI_DRIVER_TRACE_CBID_cuMipmappedArrayGetLevel: CUpti_driver_api_trace_cbid_enum = 348;
pub const CUPTI_DRIVER_TRACE_CBID_cuMipmappedArrayDestroy: CUpti_driver_api_trace_cbid_enum = 349;
pub const CUPTI_DRIVER_TRACE_CBID_cuTexRefSetMipmappedArray: CUpti_driver_api_trace_cbid_enum = 350;
pub const CUPTI_DRIVER_TRACE_CBID_cuTexRefSetMipmapFilterMode: CUpti_driver_api_trace_cbid_enum =
    351;
pub const CUPTI_DRIVER_TRACE_CBID_cuTexRefSetMipmapLevelBias: CUpti_driver_api_trace_cbid_enum =
    352;
pub const CUPTI_DRIVER_TRACE_CBID_cuTexRefSetMipmapLevelClamp: CUpti_driver_api_trace_cbid_enum =
    353;
pub const CUPTI_DRIVER_TRACE_CBID_cuTexRefSetMaxAnisotropy: CUpti_driver_api_trace_cbid_enum = 354;
pub const CUPTI_DRIVER_TRACE_CBID_cuTexRefGetMipmappedArray: CUpti_driver_api_trace_cbid_enum = 355;
pub const CUPTI_DRIVER_TRACE_CBID_cuTexRefGetMipmapFilterMode: CUpti_driver_api_trace_cbid_enum =
    356;
pub const CUPTI_DRIVER_TRACE_CBID_cuTexRefGetMipmapLevelBias: CUpti_driver_api_trace_cbid_enum =
    357;
pub const CUPTI_DRIVER_TRACE_CBID_cuTexRefGetMipmapLevelClamp: CUpti_driver_api_trace_cbid_enum =
    358;
pub const CUPTI_DRIVER_TRACE_CBID_cuTexRefGetMaxAnisotropy: CUpti_driver_api_trace_cbid_enum = 359;
pub const CUPTI_DRIVER_TRACE_CBID_cuGraphicsResourceGetMappedMipmappedArray:
    CUpti_driver_api_trace_cbid_enum = 360;
pub const CUPTI_DRIVER_TRACE_CBID_cuTexObjectGetResourceViewDesc: CUpti_driver_api_trace_cbid_enum =
    361;
pub const CUPTI_DRIVER_TRACE_CBID_cuLinkCreate: CUpti_driver_api_trace_cbid_enum = 362;
pub const CUPTI_DRIVER_TRACE_CBID_cuLinkAddData: CUpti_driver_api_trace_cbid_enum = 363;
pub const CUPTI_DRIVER_TRACE_CBID_cuLinkAddFile: CUpti_driver_api_trace_cbid_enum = 364;
pub const CUPTI_DRIVER_TRACE_CBID_cuLinkComplete: CUpti_driver_api_trace_cbid_enum = 365;
pub const CUPTI_DRIVER_TRACE_CBID_cuLinkDestroy: CUpti_driver_api_trace_cbid_enum = 366;
pub const CUPTI_DRIVER_TRACE_CBID_cuStreamCreateWithPriority: CUpti_driver_api_trace_cbid_enum =
    367;
pub const CUPTI_DRIVER_TRACE_CBID_cuStreamGetPriority: CUpti_driver_api_trace_cbid_enum = 368;
pub const CUPTI_DRIVER_TRACE_CBID_cuStreamGetFlags: CUpti_driver_api_trace_cbid_enum = 369;
pub const CUPTI_DRIVER_TRACE_CBID_cuCtxGetStreamPriorityRange: CUpti_driver_api_trace_cbid_enum =
    370;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemAllocManaged: CUpti_driver_api_trace_cbid_enum = 371;
pub const CUPTI_DRIVER_TRACE_CBID_cuGetErrorString: CUpti_driver_api_trace_cbid_enum = 372;
pub const CUPTI_DRIVER_TRACE_CBID_cuGetErrorName: CUpti_driver_api_trace_cbid_enum = 373;
pub const CUPTI_DRIVER_TRACE_CBID_cuOccupancyMaxActiveBlocksPerMultiprocessor:
    CUpti_driver_api_trace_cbid_enum = 374;
pub const CUPTI_DRIVER_TRACE_CBID_cuCompilePtx: CUpti_driver_api_trace_cbid_enum = 375;
pub const CUPTI_DRIVER_TRACE_CBID_cuBinaryFree: CUpti_driver_api_trace_cbid_enum = 376;
pub const CUPTI_DRIVER_TRACE_CBID_cuStreamAttachMemAsync: CUpti_driver_api_trace_cbid_enum = 377;
pub const CUPTI_DRIVER_TRACE_CBID_cuPointerSetAttribute: CUpti_driver_api_trace_cbid_enum = 378;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemHostRegister_v2: CUpti_driver_api_trace_cbid_enum = 379;
pub const CUPTI_DRIVER_TRACE_CBID_cuGraphicsResourceSetMapFlags_v2:
    CUpti_driver_api_trace_cbid_enum = 380;
pub const CUPTI_DRIVER_TRACE_CBID_cuLinkCreate_v2: CUpti_driver_api_trace_cbid_enum = 381;
pub const CUPTI_DRIVER_TRACE_CBID_cuLinkAddData_v2: CUpti_driver_api_trace_cbid_enum = 382;
pub const CUPTI_DRIVER_TRACE_CBID_cuLinkAddFile_v2: CUpti_driver_api_trace_cbid_enum = 383;
pub const CUPTI_DRIVER_TRACE_CBID_cuOccupancyMaxPotentialBlockSize:
    CUpti_driver_api_trace_cbid_enum = 384;
pub const CUPTI_DRIVER_TRACE_CBID_cuGLGetDevices_v2: CUpti_driver_api_trace_cbid_enum = 385;
pub const CUPTI_DRIVER_TRACE_CBID_cuDevicePrimaryCtxRetain: CUpti_driver_api_trace_cbid_enum = 386;
pub const CUPTI_DRIVER_TRACE_CBID_cuDevicePrimaryCtxRelease: CUpti_driver_api_trace_cbid_enum = 387;
pub const CUPTI_DRIVER_TRACE_CBID_cuDevicePrimaryCtxSetFlags: CUpti_driver_api_trace_cbid_enum =
    388;
pub const CUPTI_DRIVER_TRACE_CBID_cuDevicePrimaryCtxReset: CUpti_driver_api_trace_cbid_enum = 389;
pub const CUPTI_DRIVER_TRACE_CBID_cuGraphicsEGLRegisterImage: CUpti_driver_api_trace_cbid_enum =
    390;
pub const CUPTI_DRIVER_TRACE_CBID_cuCtxGetFlags: CUpti_driver_api_trace_cbid_enum = 391;
pub const CUPTI_DRIVER_TRACE_CBID_cuDevicePrimaryCtxGetState: CUpti_driver_api_trace_cbid_enum =
    392;
pub const CUPTI_DRIVER_TRACE_CBID_cuEGLStreamConsumerConnect: CUpti_driver_api_trace_cbid_enum =
    393;
pub const CUPTI_DRIVER_TRACE_CBID_cuEGLStreamConsumerDisconnect: CUpti_driver_api_trace_cbid_enum =
    394;
pub const CUPTI_DRIVER_TRACE_CBID_cuEGLStreamConsumerAcquireFrame:
    CUpti_driver_api_trace_cbid_enum = 395;
pub const CUPTI_DRIVER_TRACE_CBID_cuEGLStreamConsumerReleaseFrame:
    CUpti_driver_api_trace_cbid_enum = 396;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemcpyHtoD_v2_ptds: CUpti_driver_api_trace_cbid_enum = 397;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemcpyDtoH_v2_ptds: CUpti_driver_api_trace_cbid_enum = 398;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemcpyDtoD_v2_ptds: CUpti_driver_api_trace_cbid_enum = 399;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemcpyDtoA_v2_ptds: CUpti_driver_api_trace_cbid_enum = 400;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemcpyAtoD_v2_ptds: CUpti_driver_api_trace_cbid_enum = 401;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemcpyHtoA_v2_ptds: CUpti_driver_api_trace_cbid_enum = 402;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemcpyAtoH_v2_ptds: CUpti_driver_api_trace_cbid_enum = 403;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemcpyAtoA_v2_ptds: CUpti_driver_api_trace_cbid_enum = 404;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemcpy2D_v2_ptds: CUpti_driver_api_trace_cbid_enum = 405;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemcpy2DUnaligned_v2_ptds: CUpti_driver_api_trace_cbid_enum =
    406;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemcpy3D_v2_ptds: CUpti_driver_api_trace_cbid_enum = 407;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemcpy_ptds: CUpti_driver_api_trace_cbid_enum = 408;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemcpyPeer_ptds: CUpti_driver_api_trace_cbid_enum = 409;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemcpy3DPeer_ptds: CUpti_driver_api_trace_cbid_enum = 410;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemsetD8_v2_ptds: CUpti_driver_api_trace_cbid_enum = 411;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemsetD16_v2_ptds: CUpti_driver_api_trace_cbid_enum = 412;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemsetD32_v2_ptds: CUpti_driver_api_trace_cbid_enum = 413;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemsetD2D8_v2_ptds: CUpti_driver_api_trace_cbid_enum = 414;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemsetD2D16_v2_ptds: CUpti_driver_api_trace_cbid_enum = 415;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemsetD2D32_v2_ptds: CUpti_driver_api_trace_cbid_enum = 416;
pub const CUPTI_DRIVER_TRACE_CBID_cuGLMapBufferObject_v2_ptds: CUpti_driver_api_trace_cbid_enum =
    417;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemcpyAsync_ptsz: CUpti_driver_api_trace_cbid_enum = 418;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemcpyHtoAAsync_v2_ptsz: CUpti_driver_api_trace_cbid_enum = 419;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemcpyAtoHAsync_v2_ptsz: CUpti_driver_api_trace_cbid_enum = 420;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemcpyHtoDAsync_v2_ptsz: CUpti_driver_api_trace_cbid_enum = 421;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemcpyDtoHAsync_v2_ptsz: CUpti_driver_api_trace_cbid_enum = 422;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemcpyDtoDAsync_v2_ptsz: CUpti_driver_api_trace_cbid_enum = 423;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemcpy2DAsync_v2_ptsz: CUpti_driver_api_trace_cbid_enum = 424;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemcpy3DAsync_v2_ptsz: CUpti_driver_api_trace_cbid_enum = 425;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemcpyPeerAsync_ptsz: CUpti_driver_api_trace_cbid_enum = 426;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemcpy3DPeerAsync_ptsz: CUpti_driver_api_trace_cbid_enum = 427;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemsetD8Async_ptsz: CUpti_driver_api_trace_cbid_enum = 428;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemsetD16Async_ptsz: CUpti_driver_api_trace_cbid_enum = 429;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemsetD32Async_ptsz: CUpti_driver_api_trace_cbid_enum = 430;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemsetD2D8Async_ptsz: CUpti_driver_api_trace_cbid_enum = 431;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemsetD2D16Async_ptsz: CUpti_driver_api_trace_cbid_enum = 432;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemsetD2D32Async_ptsz: CUpti_driver_api_trace_cbid_enum = 433;
pub const CUPTI_DRIVER_TRACE_CBID_cuStreamGetPriority_ptsz: CUpti_driver_api_trace_cbid_enum = 434;
pub const CUPTI_DRIVER_TRACE_CBID_cuStreamGetFlags_ptsz: CUpti_driver_api_trace_cbid_enum = 435;
pub const CUPTI_DRIVER_TRACE_CBID_cuStreamWaitEvent_ptsz: CUpti_driver_api_trace_cbid_enum = 436;
pub const CUPTI_DRIVER_TRACE_CBID_cuStreamAddCallback_ptsz: CUpti_driver_api_trace_cbid_enum = 437;
pub const CUPTI_DRIVER_TRACE_CBID_cuStreamAttachMemAsync_ptsz: CUpti_driver_api_trace_cbid_enum =
    438;
pub const CUPTI_DRIVER_TRACE_CBID_cuStreamQuery_ptsz: CUpti_driver_api_trace_cbid_enum = 439;
pub const CUPTI_DRIVER_TRACE_CBID_cuStreamSynchronize_ptsz: CUpti_driver_api_trace_cbid_enum = 440;
pub const CUPTI_DRIVER_TRACE_CBID_cuEventRecord_ptsz: CUpti_driver_api_trace_cbid_enum = 441;
pub const CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel_ptsz: CUpti_driver_api_trace_cbid_enum = 442;
pub const CUPTI_DRIVER_TRACE_CBID_cuGraphicsMapResources_ptsz: CUpti_driver_api_trace_cbid_enum =
    443;
pub const CUPTI_DRIVER_TRACE_CBID_cuGraphicsUnmapResources_ptsz: CUpti_driver_api_trace_cbid_enum =
    444;
pub const CUPTI_DRIVER_TRACE_CBID_cuGLMapBufferObjectAsync_v2_ptsz:
    CUpti_driver_api_trace_cbid_enum = 445;
pub const CUPTI_DRIVER_TRACE_CBID_cuEGLStreamProducerConnect: CUpti_driver_api_trace_cbid_enum =
    446;
pub const CUPTI_DRIVER_TRACE_CBID_cuEGLStreamProducerDisconnect: CUpti_driver_api_trace_cbid_enum =
    447;
pub const CUPTI_DRIVER_TRACE_CBID_cuEGLStreamProducerPresentFrame:
    CUpti_driver_api_trace_cbid_enum = 448;
pub const CUPTI_DRIVER_TRACE_CBID_cuGraphicsResourceGetMappedEglFrame:
    CUpti_driver_api_trace_cbid_enum = 449;
pub const CUPTI_DRIVER_TRACE_CBID_cuPointerGetAttributes: CUpti_driver_api_trace_cbid_enum = 450;
pub const CUPTI_DRIVER_TRACE_CBID_cuOccupancyMaxActiveBlocksPerMultiprocessorWithFlags:
    CUpti_driver_api_trace_cbid_enum = 451;
pub const CUPTI_DRIVER_TRACE_CBID_cuOccupancyMaxPotentialBlockSizeWithFlags:
    CUpti_driver_api_trace_cbid_enum = 452;
pub const CUPTI_DRIVER_TRACE_CBID_cuEGLStreamProducerReturnFrame: CUpti_driver_api_trace_cbid_enum =
    453;
pub const CUPTI_DRIVER_TRACE_CBID_cuDeviceGetP2PAttribute: CUpti_driver_api_trace_cbid_enum = 454;
pub const CUPTI_DRIVER_TRACE_CBID_cuTexRefSetBorderColor: CUpti_driver_api_trace_cbid_enum = 455;
pub const CUPTI_DRIVER_TRACE_CBID_cuTexRefGetBorderColor: CUpti_driver_api_trace_cbid_enum = 456;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemAdvise: CUpti_driver_api_trace_cbid_enum = 457;
pub const CUPTI_DRIVER_TRACE_CBID_cuStreamWaitValue32: CUpti_driver_api_trace_cbid_enum = 458;
pub const CUPTI_DRIVER_TRACE_CBID_cuStreamWaitValue32_ptsz: CUpti_driver_api_trace_cbid_enum = 459;
pub const CUPTI_DRIVER_TRACE_CBID_cuStreamWriteValue32: CUpti_driver_api_trace_cbid_enum = 460;
pub const CUPTI_DRIVER_TRACE_CBID_cuStreamWriteValue32_ptsz: CUpti_driver_api_trace_cbid_enum = 461;
pub const CUPTI_DRIVER_TRACE_CBID_cuStreamBatchMemOp: CUpti_driver_api_trace_cbid_enum = 462;
pub const CUPTI_DRIVER_TRACE_CBID_cuStreamBatchMemOp_ptsz: CUpti_driver_api_trace_cbid_enum = 463;
pub const CUPTI_DRIVER_TRACE_CBID_reserved464: CUpti_driver_api_trace_cbid_enum = 464;
pub const CUPTI_DRIVER_TRACE_CBID_reserved465: CUpti_driver_api_trace_cbid_enum = 465;
pub const CUPTI_DRIVER_TRACE_CBID_cuNNSetAllocator: CUpti_driver_api_trace_cbid_enum = 466;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemPrefetchAsync: CUpti_driver_api_trace_cbid_enum = 467;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemPrefetchAsync_ptsz: CUpti_driver_api_trace_cbid_enum = 468;
pub const CUPTI_DRIVER_TRACE_CBID_reserved469: CUpti_driver_api_trace_cbid_enum = 469;
pub const CUPTI_DRIVER_TRACE_CBID_cuEGLStreamConsumerConnectWithFlags:
    CUpti_driver_api_trace_cbid_enum = 470;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemRangeGetAttribute: CUpti_driver_api_trace_cbid_enum = 471;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemRangeGetAttributes: CUpti_driver_api_trace_cbid_enum = 472;
pub const CUPTI_DRIVER_TRACE_CBID_cuStreamWaitValue64: CUpti_driver_api_trace_cbid_enum = 473;
pub const CUPTI_DRIVER_TRACE_CBID_cuStreamWaitValue64_ptsz: CUpti_driver_api_trace_cbid_enum = 474;
pub const CUPTI_DRIVER_TRACE_CBID_cuStreamWriteValue64: CUpti_driver_api_trace_cbid_enum = 475;
pub const CUPTI_DRIVER_TRACE_CBID_cuStreamWriteValue64_ptsz: CUpti_driver_api_trace_cbid_enum = 476;
pub const CUPTI_DRIVER_TRACE_CBID_cuLaunchCooperativeKernel: CUpti_driver_api_trace_cbid_enum = 477;
pub const CUPTI_DRIVER_TRACE_CBID_cuLaunchCooperativeKernel_ptsz: CUpti_driver_api_trace_cbid_enum =
    478;
pub const CUPTI_DRIVER_TRACE_CBID_cuEventCreateFromEGLSync: CUpti_driver_api_trace_cbid_enum = 479;
pub const CUPTI_DRIVER_TRACE_CBID_cuLaunchCooperativeKernelMultiDevice:
    CUpti_driver_api_trace_cbid_enum = 480;
pub const CUPTI_DRIVER_TRACE_CBID_cuFuncSetAttribute: CUpti_driver_api_trace_cbid_enum = 481;
pub const CUPTI_DRIVER_TRACE_CBID_cuDeviceGetUuid: CUpti_driver_api_trace_cbid_enum = 482;
pub const CUPTI_DRIVER_TRACE_CBID_cuStreamGetCtx: CUpti_driver_api_trace_cbid_enum = 483;
pub const CUPTI_DRIVER_TRACE_CBID_cuStreamGetCtx_ptsz: CUpti_driver_api_trace_cbid_enum = 484;
pub const CUPTI_DRIVER_TRACE_CBID_cuImportExternalMemory: CUpti_driver_api_trace_cbid_enum = 485;
pub const CUPTI_DRIVER_TRACE_CBID_cuExternalMemoryGetMappedBuffer:
    CUpti_driver_api_trace_cbid_enum = 486;
pub const CUPTI_DRIVER_TRACE_CBID_cuExternalMemoryGetMappedMipmappedArray:
    CUpti_driver_api_trace_cbid_enum = 487;
pub const CUPTI_DRIVER_TRACE_CBID_cuDestroyExternalMemory: CUpti_driver_api_trace_cbid_enum = 488;
pub const CUPTI_DRIVER_TRACE_CBID_cuImportExternalSemaphore: CUpti_driver_api_trace_cbid_enum = 489;
pub const CUPTI_DRIVER_TRACE_CBID_cuSignalExternalSemaphoresAsync:
    CUpti_driver_api_trace_cbid_enum = 490;
pub const CUPTI_DRIVER_TRACE_CBID_cuSignalExternalSemaphoresAsync_ptsz:
    CUpti_driver_api_trace_cbid_enum = 491;
pub const CUPTI_DRIVER_TRACE_CBID_cuWaitExternalSemaphoresAsync: CUpti_driver_api_trace_cbid_enum =
    492;
pub const CUPTI_DRIVER_TRACE_CBID_cuWaitExternalSemaphoresAsync_ptsz:
    CUpti_driver_api_trace_cbid_enum = 493;
pub const CUPTI_DRIVER_TRACE_CBID_cuDestroyExternalSemaphore: CUpti_driver_api_trace_cbid_enum =
    494;
pub const CUPTI_DRIVER_TRACE_CBID_cuStreamBeginCapture: CUpti_driver_api_trace_cbid_enum = 495;
pub const CUPTI_DRIVER_TRACE_CBID_cuStreamBeginCapture_ptsz: CUpti_driver_api_trace_cbid_enum = 496;
pub const CUPTI_DRIVER_TRACE_CBID_cuStreamEndCapture: CUpti_driver_api_trace_cbid_enum = 497;
pub const CUPTI_DRIVER_TRACE_CBID_cuStreamEndCapture_ptsz: CUpti_driver_api_trace_cbid_enum = 498;
pub const CUPTI_DRIVER_TRACE_CBID_cuStreamIsCapturing: CUpti_driver_api_trace_cbid_enum = 499;
pub const CUPTI_DRIVER_TRACE_CBID_cuStreamIsCapturing_ptsz: CUpti_driver_api_trace_cbid_enum = 500;
pub const CUPTI_DRIVER_TRACE_CBID_cuGraphCreate: CUpti_driver_api_trace_cbid_enum = 501;
pub const CUPTI_DRIVER_TRACE_CBID_cuGraphAddKernelNode: CUpti_driver_api_trace_cbid_enum = 502;
pub const CUPTI_DRIVER_TRACE_CBID_cuGraphKernelNodeGetParams: CUpti_driver_api_trace_cbid_enum =
    503;
pub const CUPTI_DRIVER_TRACE_CBID_cuGraphAddMemcpyNode: CUpti_driver_api_trace_cbid_enum = 504;
pub const CUPTI_DRIVER_TRACE_CBID_cuGraphMemcpyNodeGetParams: CUpti_driver_api_trace_cbid_enum =
    505;
pub const CUPTI_DRIVER_TRACE_CBID_cuGraphAddMemsetNode: CUpti_driver_api_trace_cbid_enum = 506;
pub const CUPTI_DRIVER_TRACE_CBID_cuGraphMemsetNodeGetParams: CUpti_driver_api_trace_cbid_enum =
    507;
pub const CUPTI_DRIVER_TRACE_CBID_cuGraphMemsetNodeSetParams: CUpti_driver_api_trace_cbid_enum =
    508;
pub const CUPTI_DRIVER_TRACE_CBID_cuGraphNodeGetType: CUpti_driver_api_trace_cbid_enum = 509;
pub const CUPTI_DRIVER_TRACE_CBID_cuGraphGetRootNodes: CUpti_driver_api_trace_cbid_enum = 510;
pub const CUPTI_DRIVER_TRACE_CBID_cuGraphNodeGetDependencies: CUpti_driver_api_trace_cbid_enum =
    511;
pub const CUPTI_DRIVER_TRACE_CBID_cuGraphNodeGetDependentNodes: CUpti_driver_api_trace_cbid_enum =
    512;
pub const CUPTI_DRIVER_TRACE_CBID_cuGraphInstantiate: CUpti_driver_api_trace_cbid_enum = 513;
pub const CUPTI_DRIVER_TRACE_CBID_cuGraphLaunch: CUpti_driver_api_trace_cbid_enum = 514;
pub const CUPTI_DRIVER_TRACE_CBID_cuGraphLaunch_ptsz: CUpti_driver_api_trace_cbid_enum = 515;
pub const CUPTI_DRIVER_TRACE_CBID_cuGraphExecDestroy: CUpti_driver_api_trace_cbid_enum = 516;
pub const CUPTI_DRIVER_TRACE_CBID_cuGraphDestroy: CUpti_driver_api_trace_cbid_enum = 517;
pub const CUPTI_DRIVER_TRACE_CBID_cuGraphAddDependencies: CUpti_driver_api_trace_cbid_enum = 518;
pub const CUPTI_DRIVER_TRACE_CBID_cuGraphRemoveDependencies: CUpti_driver_api_trace_cbid_enum = 519;
pub const CUPTI_DRIVER_TRACE_CBID_cuGraphMemcpyNodeSetParams: CUpti_driver_api_trace_cbid_enum =
    520;
pub const CUPTI_DRIVER_TRACE_CBID_cuGraphKernelNodeSetParams: CUpti_driver_api_trace_cbid_enum =
    521;
pub const CUPTI_DRIVER_TRACE_CBID_cuGraphDestroyNode: CUpti_driver_api_trace_cbid_enum = 522;
pub const CUPTI_DRIVER_TRACE_CBID_cuGraphClone: CUpti_driver_api_trace_cbid_enum = 523;
pub const CUPTI_DRIVER_TRACE_CBID_cuGraphNodeFindInClone: CUpti_driver_api_trace_cbid_enum = 524;
pub const CUPTI_DRIVER_TRACE_CBID_cuGraphAddChildGraphNode: CUpti_driver_api_trace_cbid_enum = 525;
pub const CUPTI_DRIVER_TRACE_CBID_cuGraphAddEmptyNode: CUpti_driver_api_trace_cbid_enum = 526;
pub const CUPTI_DRIVER_TRACE_CBID_cuLaunchHostFunc: CUpti_driver_api_trace_cbid_enum = 527;
pub const CUPTI_DRIVER_TRACE_CBID_cuLaunchHostFunc_ptsz: CUpti_driver_api_trace_cbid_enum = 528;
pub const CUPTI_DRIVER_TRACE_CBID_cuGraphChildGraphNodeGetGraph: CUpti_driver_api_trace_cbid_enum =
    529;
pub const CUPTI_DRIVER_TRACE_CBID_cuGraphAddHostNode: CUpti_driver_api_trace_cbid_enum = 530;
pub const CUPTI_DRIVER_TRACE_CBID_cuGraphHostNodeGetParams: CUpti_driver_api_trace_cbid_enum = 531;
pub const CUPTI_DRIVER_TRACE_CBID_cuDeviceGetLuid: CUpti_driver_api_trace_cbid_enum = 532;
pub const CUPTI_DRIVER_TRACE_CBID_cuGraphHostNodeSetParams: CUpti_driver_api_trace_cbid_enum = 533;
pub const CUPTI_DRIVER_TRACE_CBID_cuGraphGetNodes: CUpti_driver_api_trace_cbid_enum = 534;
pub const CUPTI_DRIVER_TRACE_CBID_cuGraphGetEdges: CUpti_driver_api_trace_cbid_enum = 535;
pub const CUPTI_DRIVER_TRACE_CBID_cuStreamGetCaptureInfo: CUpti_driver_api_trace_cbid_enum = 536;
pub const CUPTI_DRIVER_TRACE_CBID_cuStreamGetCaptureInfo_ptsz: CUpti_driver_api_trace_cbid_enum =
    537;
pub const CUPTI_DRIVER_TRACE_CBID_cuGraphExecKernelNodeSetParams: CUpti_driver_api_trace_cbid_enum =
    538;
pub const CUPTI_DRIVER_TRACE_CBID_cuStreamBeginCapture_v2: CUpti_driver_api_trace_cbid_enum = 539;
pub const CUPTI_DRIVER_TRACE_CBID_cuStreamBeginCapture_v2_ptsz: CUpti_driver_api_trace_cbid_enum =
    540;
pub const CUPTI_DRIVER_TRACE_CBID_cuThreadExchangeStreamCaptureMode:
    CUpti_driver_api_trace_cbid_enum = 541;
pub const CUPTI_DRIVER_TRACE_CBID_cuDeviceGetNvSciSyncAttributes: CUpti_driver_api_trace_cbid_enum =
    542;
pub const CUPTI_DRIVER_TRACE_CBID_cuOccupancyAvailableDynamicSMemPerBlock:
    CUpti_driver_api_trace_cbid_enum = 543;
pub const CUPTI_DRIVER_TRACE_CBID_cuDevicePrimaryCtxRelease_v2: CUpti_driver_api_trace_cbid_enum =
    544;
pub const CUPTI_DRIVER_TRACE_CBID_cuDevicePrimaryCtxReset_v2: CUpti_driver_api_trace_cbid_enum =
    545;
pub const CUPTI_DRIVER_TRACE_CBID_cuDevicePrimaryCtxSetFlags_v2: CUpti_driver_api_trace_cbid_enum =
    546;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemAddressReserve: CUpti_driver_api_trace_cbid_enum = 547;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemAddressFree: CUpti_driver_api_trace_cbid_enum = 548;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemCreate: CUpti_driver_api_trace_cbid_enum = 549;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemRelease: CUpti_driver_api_trace_cbid_enum = 550;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemMap: CUpti_driver_api_trace_cbid_enum = 551;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemUnmap: CUpti_driver_api_trace_cbid_enum = 552;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemSetAccess: CUpti_driver_api_trace_cbid_enum = 553;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemExportToShareableHandle: CUpti_driver_api_trace_cbid_enum =
    554;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemImportFromShareableHandle: CUpti_driver_api_trace_cbid_enum =
    555;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemGetAllocationGranularity: CUpti_driver_api_trace_cbid_enum =
    556;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemGetAllocationPropertiesFromHandle:
    CUpti_driver_api_trace_cbid_enum = 557;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemGetAccess: CUpti_driver_api_trace_cbid_enum = 558;
pub const CUPTI_DRIVER_TRACE_CBID_cuStreamSetFlags: CUpti_driver_api_trace_cbid_enum = 559;
pub const CUPTI_DRIVER_TRACE_CBID_cuStreamSetFlags_ptsz: CUpti_driver_api_trace_cbid_enum = 560;
pub const CUPTI_DRIVER_TRACE_CBID_cuGraphExecUpdate: CUpti_driver_api_trace_cbid_enum = 561;
pub const CUPTI_DRIVER_TRACE_CBID_cuGraphExecMemcpyNodeSetParams: CUpti_driver_api_trace_cbid_enum =
    562;
pub const CUPTI_DRIVER_TRACE_CBID_cuGraphExecMemsetNodeSetParams: CUpti_driver_api_trace_cbid_enum =
    563;
pub const CUPTI_DRIVER_TRACE_CBID_cuGraphExecHostNodeSetParams: CUpti_driver_api_trace_cbid_enum =
    564;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemRetainAllocationHandle: CUpti_driver_api_trace_cbid_enum =
    565;
pub const CUPTI_DRIVER_TRACE_CBID_cuFuncGetModule: CUpti_driver_api_trace_cbid_enum = 566;
pub const CUPTI_DRIVER_TRACE_CBID_cuIpcOpenMemHandle_v2: CUpti_driver_api_trace_cbid_enum = 567;
pub const CUPTI_DRIVER_TRACE_CBID_cuCtxResetPersistingL2Cache: CUpti_driver_api_trace_cbid_enum =
    568;
pub const CUPTI_DRIVER_TRACE_CBID_cuGraphKernelNodeCopyAttributes:
    CUpti_driver_api_trace_cbid_enum = 569;
pub const CUPTI_DRIVER_TRACE_CBID_cuGraphKernelNodeGetAttribute: CUpti_driver_api_trace_cbid_enum =
    570;
pub const CUPTI_DRIVER_TRACE_CBID_cuGraphKernelNodeSetAttribute: CUpti_driver_api_trace_cbid_enum =
    571;
pub const CUPTI_DRIVER_TRACE_CBID_cuStreamCopyAttributes: CUpti_driver_api_trace_cbid_enum = 572;
pub const CUPTI_DRIVER_TRACE_CBID_cuStreamCopyAttributes_ptsz: CUpti_driver_api_trace_cbid_enum =
    573;
pub const CUPTI_DRIVER_TRACE_CBID_cuStreamGetAttribute: CUpti_driver_api_trace_cbid_enum = 574;
pub const CUPTI_DRIVER_TRACE_CBID_cuStreamGetAttribute_ptsz: CUpti_driver_api_trace_cbid_enum = 575;
pub const CUPTI_DRIVER_TRACE_CBID_cuStreamSetAttribute: CUpti_driver_api_trace_cbid_enum = 576;
pub const CUPTI_DRIVER_TRACE_CBID_cuStreamSetAttribute_ptsz: CUpti_driver_api_trace_cbid_enum = 577;
pub const CUPTI_DRIVER_TRACE_CBID_cuGraphInstantiate_v2: CUpti_driver_api_trace_cbid_enum = 578;
pub const CUPTI_DRIVER_TRACE_CBID_cuDeviceGetTexture1DLinearMaxWidth:
    CUpti_driver_api_trace_cbid_enum = 579;
pub const CUPTI_DRIVER_TRACE_CBID_cuGraphUpload: CUpti_driver_api_trace_cbid_enum = 580;
pub const CUPTI_DRIVER_TRACE_CBID_cuGraphUpload_ptsz: CUpti_driver_api_trace_cbid_enum = 581;
pub const CUPTI_DRIVER_TRACE_CBID_cuArrayGetSparseProperties: CUpti_driver_api_trace_cbid_enum =
    582;
pub const CUPTI_DRIVER_TRACE_CBID_cuMipmappedArrayGetSparseProperties:
    CUpti_driver_api_trace_cbid_enum = 583;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemMapArrayAsync: CUpti_driver_api_trace_cbid_enum = 584;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemMapArrayAsync_ptsz: CUpti_driver_api_trace_cbid_enum = 585;
pub const CUPTI_DRIVER_TRACE_CBID_cuGraphExecChildGraphNodeSetParams:
    CUpti_driver_api_trace_cbid_enum = 586;
pub const CUPTI_DRIVER_TRACE_CBID_cuEventRecordWithFlags: CUpti_driver_api_trace_cbid_enum = 587;
pub const CUPTI_DRIVER_TRACE_CBID_cuEventRecordWithFlags_ptsz: CUpti_driver_api_trace_cbid_enum =
    588;
pub const CUPTI_DRIVER_TRACE_CBID_cuGraphAddEventRecordNode: CUpti_driver_api_trace_cbid_enum = 589;
pub const CUPTI_DRIVER_TRACE_CBID_cuGraphAddEventWaitNode: CUpti_driver_api_trace_cbid_enum = 590;
pub const CUPTI_DRIVER_TRACE_CBID_cuGraphEventRecordNodeGetEvent: CUpti_driver_api_trace_cbid_enum =
    591;
pub const CUPTI_DRIVER_TRACE_CBID_cuGraphEventWaitNodeGetEvent: CUpti_driver_api_trace_cbid_enum =
    592;
pub const CUPTI_DRIVER_TRACE_CBID_cuGraphEventRecordNodeSetEvent: CUpti_driver_api_trace_cbid_enum =
    593;
pub const CUPTI_DRIVER_TRACE_CBID_cuGraphEventWaitNodeSetEvent: CUpti_driver_api_trace_cbid_enum =
    594;
pub const CUPTI_DRIVER_TRACE_CBID_cuGraphExecEventRecordNodeSetEvent:
    CUpti_driver_api_trace_cbid_enum = 595;
pub const CUPTI_DRIVER_TRACE_CBID_cuGraphExecEventWaitNodeSetEvent:
    CUpti_driver_api_trace_cbid_enum = 596;
pub const CUPTI_DRIVER_TRACE_CBID_cuArrayGetPlane: CUpti_driver_api_trace_cbid_enum = 597;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemAllocAsync: CUpti_driver_api_trace_cbid_enum = 598;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemAllocAsync_ptsz: CUpti_driver_api_trace_cbid_enum = 599;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemFreeAsync: CUpti_driver_api_trace_cbid_enum = 600;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemFreeAsync_ptsz: CUpti_driver_api_trace_cbid_enum = 601;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemPoolTrimTo: CUpti_driver_api_trace_cbid_enum = 602;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemPoolSetAttribute: CUpti_driver_api_trace_cbid_enum = 603;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemPoolGetAttribute: CUpti_driver_api_trace_cbid_enum = 604;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemPoolSetAccess: CUpti_driver_api_trace_cbid_enum = 605;
pub const CUPTI_DRIVER_TRACE_CBID_cuDeviceGetDefaultMemPool: CUpti_driver_api_trace_cbid_enum = 606;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemPoolCreate: CUpti_driver_api_trace_cbid_enum = 607;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemPoolDestroy: CUpti_driver_api_trace_cbid_enum = 608;
pub const CUPTI_DRIVER_TRACE_CBID_cuDeviceSetMemPool: CUpti_driver_api_trace_cbid_enum = 609;
pub const CUPTI_DRIVER_TRACE_CBID_cuDeviceGetMemPool: CUpti_driver_api_trace_cbid_enum = 610;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemAllocFromPoolAsync: CUpti_driver_api_trace_cbid_enum = 611;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemAllocFromPoolAsync_ptsz: CUpti_driver_api_trace_cbid_enum =
    612;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemPoolExportToShareableHandle:
    CUpti_driver_api_trace_cbid_enum = 613;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemPoolImportFromShareableHandle:
    CUpti_driver_api_trace_cbid_enum = 614;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemPoolExportPointer: CUpti_driver_api_trace_cbid_enum = 615;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemPoolImportPointer: CUpti_driver_api_trace_cbid_enum = 616;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemPoolGetAccess: CUpti_driver_api_trace_cbid_enum = 617;
pub const CUPTI_DRIVER_TRACE_CBID_cuGraphAddExternalSemaphoresSignalNode:
    CUpti_driver_api_trace_cbid_enum = 618;
pub const CUPTI_DRIVER_TRACE_CBID_cuGraphExternalSemaphoresSignalNodeGetParams:
    CUpti_driver_api_trace_cbid_enum = 619;
pub const CUPTI_DRIVER_TRACE_CBID_cuGraphExternalSemaphoresSignalNodeSetParams:
    CUpti_driver_api_trace_cbid_enum = 620;
pub const CUPTI_DRIVER_TRACE_CBID_cuGraphAddExternalSemaphoresWaitNode:
    CUpti_driver_api_trace_cbid_enum = 621;
pub const CUPTI_DRIVER_TRACE_CBID_cuGraphExternalSemaphoresWaitNodeGetParams:
    CUpti_driver_api_trace_cbid_enum = 622;
pub const CUPTI_DRIVER_TRACE_CBID_cuGraphExternalSemaphoresWaitNodeSetParams:
    CUpti_driver_api_trace_cbid_enum = 623;
pub const CUPTI_DRIVER_TRACE_CBID_cuGraphExecExternalSemaphoresSignalNodeSetParams:
    CUpti_driver_api_trace_cbid_enum = 624;
pub const CUPTI_DRIVER_TRACE_CBID_cuGraphExecExternalSemaphoresWaitNodeSetParams:
    CUpti_driver_api_trace_cbid_enum = 625;
pub const CUPTI_DRIVER_TRACE_CBID_cuGetProcAddress: CUpti_driver_api_trace_cbid_enum = 626;
pub const CUPTI_DRIVER_TRACE_CBID_cuFlushGPUDirectRDMAWrites: CUpti_driver_api_trace_cbid_enum =
    627;
pub const CUPTI_DRIVER_TRACE_CBID_cuGraphDebugDotPrint: CUpti_driver_api_trace_cbid_enum = 628;
pub const CUPTI_DRIVER_TRACE_CBID_cuStreamGetCaptureInfo_v2: CUpti_driver_api_trace_cbid_enum = 629;
pub const CUPTI_DRIVER_TRACE_CBID_cuStreamGetCaptureInfo_v2_ptsz: CUpti_driver_api_trace_cbid_enum =
    630;
pub const CUPTI_DRIVER_TRACE_CBID_cuStreamUpdateCaptureDependencies:
    CUpti_driver_api_trace_cbid_enum = 631;
pub const CUPTI_DRIVER_TRACE_CBID_cuStreamUpdateCaptureDependencies_ptsz:
    CUpti_driver_api_trace_cbid_enum = 632;
pub const CUPTI_DRIVER_TRACE_CBID_cuUserObjectCreate: CUpti_driver_api_trace_cbid_enum = 633;
pub const CUPTI_DRIVER_TRACE_CBID_cuUserObjectRetain: CUpti_driver_api_trace_cbid_enum = 634;
pub const CUPTI_DRIVER_TRACE_CBID_cuUserObjectRelease: CUpti_driver_api_trace_cbid_enum = 635;
pub const CUPTI_DRIVER_TRACE_CBID_cuGraphRetainUserObject: CUpti_driver_api_trace_cbid_enum = 636;
pub const CUPTI_DRIVER_TRACE_CBID_cuGraphReleaseUserObject: CUpti_driver_api_trace_cbid_enum = 637;
pub const CUPTI_DRIVER_TRACE_CBID_cuGraphAddMemAllocNode: CUpti_driver_api_trace_cbid_enum = 638;
pub const CUPTI_DRIVER_TRACE_CBID_cuGraphAddMemFreeNode: CUpti_driver_api_trace_cbid_enum = 639;
pub const CUPTI_DRIVER_TRACE_CBID_cuDeviceGraphMemTrim: CUpti_driver_api_trace_cbid_enum = 640;
pub const CUPTI_DRIVER_TRACE_CBID_cuDeviceGetGraphMemAttribute: CUpti_driver_api_trace_cbid_enum =
    641;
pub const CUPTI_DRIVER_TRACE_CBID_cuDeviceSetGraphMemAttribute: CUpti_driver_api_trace_cbid_enum =
    642;
pub const CUPTI_DRIVER_TRACE_CBID_cuGraphInstantiateWithFlags: CUpti_driver_api_trace_cbid_enum =
    643;
pub const CUPTI_DRIVER_TRACE_CBID_cuDeviceGetExecAffinitySupport: CUpti_driver_api_trace_cbid_enum =
    644;
pub const CUPTI_DRIVER_TRACE_CBID_cuCtxCreate_v3: CUpti_driver_api_trace_cbid_enum = 645;
pub const CUPTI_DRIVER_TRACE_CBID_cuCtxGetExecAffinity: CUpti_driver_api_trace_cbid_enum = 646;
pub const CUPTI_DRIVER_TRACE_CBID_cuDeviceGetUuid_v2: CUpti_driver_api_trace_cbid_enum = 647;
pub const CUPTI_DRIVER_TRACE_CBID_cuGraphMemAllocNodeGetParams: CUpti_driver_api_trace_cbid_enum =
    648;
pub const CUPTI_DRIVER_TRACE_CBID_cuGraphMemFreeNodeGetParams: CUpti_driver_api_trace_cbid_enum =
    649;
pub const CUPTI_DRIVER_TRACE_CBID_cuGraphNodeSetEnabled: CUpti_driver_api_trace_cbid_enum = 650;
pub const CUPTI_DRIVER_TRACE_CBID_cuGraphNodeGetEnabled: CUpti_driver_api_trace_cbid_enum = 651;
pub const CUPTI_DRIVER_TRACE_CBID_cuLaunchKernelEx: CUpti_driver_api_trace_cbid_enum = 652;
pub const CUPTI_DRIVER_TRACE_CBID_cuLaunchKernelEx_ptsz: CUpti_driver_api_trace_cbid_enum = 653;
pub const CUPTI_DRIVER_TRACE_CBID_cuArrayGetMemoryRequirements: CUpti_driver_api_trace_cbid_enum =
    654;
pub const CUPTI_DRIVER_TRACE_CBID_cuMipmappedArrayGetMemoryRequirements:
    CUpti_driver_api_trace_cbid_enum = 655;
pub const CUPTI_DRIVER_TRACE_CBID_cuGraphInstantiateWithParams: CUpti_driver_api_trace_cbid_enum =
    656;
pub const CUPTI_DRIVER_TRACE_CBID_cuGraphInstantiateWithParams_ptsz:
    CUpti_driver_api_trace_cbid_enum = 657;
pub const CUPTI_DRIVER_TRACE_CBID_cuGraphExecGetFlags: CUpti_driver_api_trace_cbid_enum = 658;
pub const CUPTI_DRIVER_TRACE_CBID_cuStreamWaitValue32_v2: CUpti_driver_api_trace_cbid_enum = 659;
pub const CUPTI_DRIVER_TRACE_CBID_cuStreamWaitValue32_v2_ptsz: CUpti_driver_api_trace_cbid_enum =
    660;
pub const CUPTI_DRIVER_TRACE_CBID_cuStreamWaitValue64_v2: CUpti_driver_api_trace_cbid_enum = 661;
pub const CUPTI_DRIVER_TRACE_CBID_cuStreamWaitValue64_v2_ptsz: CUpti_driver_api_trace_cbid_enum =
    662;
pub const CUPTI_DRIVER_TRACE_CBID_cuStreamWriteValue32_v2: CUpti_driver_api_trace_cbid_enum = 663;
pub const CUPTI_DRIVER_TRACE_CBID_cuStreamWriteValue32_v2_ptsz: CUpti_driver_api_trace_cbid_enum =
    664;
pub const CUPTI_DRIVER_TRACE_CBID_cuStreamWriteValue64_v2: CUpti_driver_api_trace_cbid_enum = 665;
pub const CUPTI_DRIVER_TRACE_CBID_cuStreamWriteValue64_v2_ptsz: CUpti_driver_api_trace_cbid_enum =
    666;
pub const CUPTI_DRIVER_TRACE_CBID_cuStreamBatchMemOp_v2: CUpti_driver_api_trace_cbid_enum = 667;
pub const CUPTI_DRIVER_TRACE_CBID_cuStreamBatchMemOp_v2_ptsz: CUpti_driver_api_trace_cbid_enum =
    668;
pub const CUPTI_DRIVER_TRACE_CBID_cuGraphAddBatchMemOpNode: CUpti_driver_api_trace_cbid_enum = 669;
pub const CUPTI_DRIVER_TRACE_CBID_cuGraphBatchMemOpNodeGetParams: CUpti_driver_api_trace_cbid_enum =
    670;
pub const CUPTI_DRIVER_TRACE_CBID_cuGraphBatchMemOpNodeSetParams: CUpti_driver_api_trace_cbid_enum =
    671;
pub const CUPTI_DRIVER_TRACE_CBID_cuGraphExecBatchMemOpNodeSetParams:
    CUpti_driver_api_trace_cbid_enum = 672;
pub const CUPTI_DRIVER_TRACE_CBID_cuModuleGetLoadingMode: CUpti_driver_api_trace_cbid_enum = 673;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemGetHandleForAddressRange: CUpti_driver_api_trace_cbid_enum =
    674;
pub const CUPTI_DRIVER_TRACE_CBID_cuOccupancyMaxPotentialClusterSize:
    CUpti_driver_api_trace_cbid_enum = 675;
pub const CUPTI_DRIVER_TRACE_CBID_cuOccupancyMaxActiveClusters: CUpti_driver_api_trace_cbid_enum =
    676;
pub const CUPTI_DRIVER_TRACE_CBID_cuGetProcAddress_v2: CUpti_driver_api_trace_cbid_enum = 677;
pub const CUPTI_DRIVER_TRACE_CBID_cuLibraryLoadData: CUpti_driver_api_trace_cbid_enum = 678;
pub const CUPTI_DRIVER_TRACE_CBID_cuLibraryLoadFromFile: CUpti_driver_api_trace_cbid_enum = 679;
pub const CUPTI_DRIVER_TRACE_CBID_cuLibraryUnload: CUpti_driver_api_trace_cbid_enum = 680;
pub const CUPTI_DRIVER_TRACE_CBID_cuLibraryGetKernel: CUpti_driver_api_trace_cbid_enum = 681;
pub const CUPTI_DRIVER_TRACE_CBID_cuLibraryGetModule: CUpti_driver_api_trace_cbid_enum = 682;
pub const CUPTI_DRIVER_TRACE_CBID_cuKernelGetFunction: CUpti_driver_api_trace_cbid_enum = 683;
pub const CUPTI_DRIVER_TRACE_CBID_cuLibraryGetGlobal: CUpti_driver_api_trace_cbid_enum = 684;
pub const CUPTI_DRIVER_TRACE_CBID_cuLibraryGetManaged: CUpti_driver_api_trace_cbid_enum = 685;
pub const CUPTI_DRIVER_TRACE_CBID_cuKernelGetAttribute: CUpti_driver_api_trace_cbid_enum = 686;
pub const CUPTI_DRIVER_TRACE_CBID_cuKernelSetAttribute: CUpti_driver_api_trace_cbid_enum = 687;
pub const CUPTI_DRIVER_TRACE_CBID_cuKernelSetCacheConfig: CUpti_driver_api_trace_cbid_enum = 688;
pub const CUPTI_DRIVER_TRACE_CBID_cuGraphAddKernelNode_v2: CUpti_driver_api_trace_cbid_enum = 689;
pub const CUPTI_DRIVER_TRACE_CBID_cuGraphKernelNodeGetParams_v2: CUpti_driver_api_trace_cbid_enum =
    690;
pub const CUPTI_DRIVER_TRACE_CBID_cuGraphKernelNodeSetParams_v2: CUpti_driver_api_trace_cbid_enum =
    691;
pub const CUPTI_DRIVER_TRACE_CBID_cuGraphExecKernelNodeSetParams_v2:
    CUpti_driver_api_trace_cbid_enum = 692;
pub const CUPTI_DRIVER_TRACE_CBID_cuStreamGetId: CUpti_driver_api_trace_cbid_enum = 693;
pub const CUPTI_DRIVER_TRACE_CBID_cuStreamGetId_ptsz: CUpti_driver_api_trace_cbid_enum = 694;
pub const CUPTI_DRIVER_TRACE_CBID_cuCtxGetId: CUpti_driver_api_trace_cbid_enum = 695;
pub const CUPTI_DRIVER_TRACE_CBID_cuGraphExecUpdate_v2: CUpti_driver_api_trace_cbid_enum = 696;
pub const CUPTI_DRIVER_TRACE_CBID_cuTensorMapEncodeTiled: CUpti_driver_api_trace_cbid_enum = 697;
pub const CUPTI_DRIVER_TRACE_CBID_cuTensorMapEncodeIm2col: CUpti_driver_api_trace_cbid_enum = 698;
pub const CUPTI_DRIVER_TRACE_CBID_cuTensorMapReplaceAddress: CUpti_driver_api_trace_cbid_enum = 699;
pub const CUPTI_DRIVER_TRACE_CBID_cuLibraryGetUnifiedFunction: CUpti_driver_api_trace_cbid_enum =
    700;
pub const CUPTI_DRIVER_TRACE_CBID_cuCoredumpGetAttribute: CUpti_driver_api_trace_cbid_enum = 701;
pub const CUPTI_DRIVER_TRACE_CBID_cuCoredumpGetAttributeGlobal: CUpti_driver_api_trace_cbid_enum =
    702;
pub const CUPTI_DRIVER_TRACE_CBID_cuCoredumpSetAttribute: CUpti_driver_api_trace_cbid_enum = 703;
pub const CUPTI_DRIVER_TRACE_CBID_cuCoredumpSetAttributeGlobal: CUpti_driver_api_trace_cbid_enum =
    704;
pub const CUPTI_DRIVER_TRACE_CBID_cuCtxSetFlags: CUpti_driver_api_trace_cbid_enum = 705;
pub const CUPTI_DRIVER_TRACE_CBID_cuMulticastCreate: CUpti_driver_api_trace_cbid_enum = 706;
pub const CUPTI_DRIVER_TRACE_CBID_cuMulticastAddDevice: CUpti_driver_api_trace_cbid_enum = 707;
pub const CUPTI_DRIVER_TRACE_CBID_cuMulticastBindMem: CUpti_driver_api_trace_cbid_enum = 708;
pub const CUPTI_DRIVER_TRACE_CBID_cuMulticastBindAddr: CUpti_driver_api_trace_cbid_enum = 709;
pub const CUPTI_DRIVER_TRACE_CBID_cuMulticastUnbind: CUpti_driver_api_trace_cbid_enum = 710;
pub const CUPTI_DRIVER_TRACE_CBID_cuMulticastGetGranularity: CUpti_driver_api_trace_cbid_enum = 711;
pub const CUPTI_DRIVER_TRACE_CBID_cuGraphAddNode: CUpti_driver_api_trace_cbid_enum = 712;
pub const CUPTI_DRIVER_TRACE_CBID_cuGraphNodeSetParams: CUpti_driver_api_trace_cbid_enum = 713;
pub const CUPTI_DRIVER_TRACE_CBID_cuGraphExecNodeSetParams: CUpti_driver_api_trace_cbid_enum = 714;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemAdvise_v2: CUpti_driver_api_trace_cbid_enum = 715;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemPrefetchAsync_v2: CUpti_driver_api_trace_cbid_enum = 716;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemPrefetchAsync_v2_ptsz: CUpti_driver_api_trace_cbid_enum =
    717;
pub const CUPTI_DRIVER_TRACE_CBID_cuFuncGetName: CUpti_driver_api_trace_cbid_enum = 718;
pub const CUPTI_DRIVER_TRACE_CBID_cuKernelGetName: CUpti_driver_api_trace_cbid_enum = 719;
pub const CUPTI_DRIVER_TRACE_CBID_cuStreamBeginCaptureToGraph: CUpti_driver_api_trace_cbid_enum =
    720;
pub const CUPTI_DRIVER_TRACE_CBID_cuStreamBeginCaptureToGraph_ptsz:
    CUpti_driver_api_trace_cbid_enum = 721;
pub const CUPTI_DRIVER_TRACE_CBID_cuGraphConditionalHandleCreate: CUpti_driver_api_trace_cbid_enum =
    722;
pub const CUPTI_DRIVER_TRACE_CBID_cuGraphAddNode_v2: CUpti_driver_api_trace_cbid_enum = 723;
pub const CUPTI_DRIVER_TRACE_CBID_cuGraphGetEdges_v2: CUpti_driver_api_trace_cbid_enum = 724;
pub const CUPTI_DRIVER_TRACE_CBID_cuGraphNodeGetDependencies_v2: CUpti_driver_api_trace_cbid_enum =
    725;
pub const CUPTI_DRIVER_TRACE_CBID_cuGraphNodeGetDependentNodes_v2:
    CUpti_driver_api_trace_cbid_enum = 726;
pub const CUPTI_DRIVER_TRACE_CBID_cuGraphAddDependencies_v2: CUpti_driver_api_trace_cbid_enum = 727;
pub const CUPTI_DRIVER_TRACE_CBID_cuGraphRemoveDependencies_v2: CUpti_driver_api_trace_cbid_enum =
    728;
pub const CUPTI_DRIVER_TRACE_CBID_cuStreamGetCaptureInfo_v3: CUpti_driver_api_trace_cbid_enum = 729;
pub const CUPTI_DRIVER_TRACE_CBID_cuStreamGetCaptureInfo_v3_ptsz: CUpti_driver_api_trace_cbid_enum =
    730;
pub const CUPTI_DRIVER_TRACE_CBID_cuStreamUpdateCaptureDependencies_v2:
    CUpti_driver_api_trace_cbid_enum = 731;
pub const CUPTI_DRIVER_TRACE_CBID_cuStreamUpdateCaptureDependencies_v2_ptsz:
    CUpti_driver_api_trace_cbid_enum = 732;
pub const CUPTI_DRIVER_TRACE_CBID_cuFuncGetParamInfo: CUpti_driver_api_trace_cbid_enum = 733;
pub const CUPTI_DRIVER_TRACE_CBID_cuKernelGetParamInfo: CUpti_driver_api_trace_cbid_enum = 734;
pub const CUPTI_DRIVER_TRACE_CBID_cuDeviceRegisterAsyncNotification:
    CUpti_driver_api_trace_cbid_enum = 735;
pub const CUPTI_DRIVER_TRACE_CBID_cuDeviceUnregisterAsyncNotification:
    CUpti_driver_api_trace_cbid_enum = 736;
pub const CUPTI_DRIVER_TRACE_CBID_cuModuleGetFunctionCount: CUpti_driver_api_trace_cbid_enum = 737;
pub const CUPTI_DRIVER_TRACE_CBID_cuModuleEnumerateFunctions: CUpti_driver_api_trace_cbid_enum =
    738;
pub const CUPTI_DRIVER_TRACE_CBID_cuLibraryGetKernelCount: CUpti_driver_api_trace_cbid_enum = 739;
pub const CUPTI_DRIVER_TRACE_CBID_cuLibraryEnumerateKernels: CUpti_driver_api_trace_cbid_enum = 740;
pub const CUPTI_DRIVER_TRACE_CBID_cuFuncIsLoaded: CUpti_driver_api_trace_cbid_enum = 741;
pub const CUPTI_DRIVER_TRACE_CBID_cuFuncLoad: CUpti_driver_api_trace_cbid_enum = 742;
pub const CUPTI_DRIVER_TRACE_CBID_cuGreenCtxCreate: CUpti_driver_api_trace_cbid_enum = 743;
pub const CUPTI_DRIVER_TRACE_CBID_cuGreenCtxDestroy: CUpti_driver_api_trace_cbid_enum = 744;
pub const CUPTI_DRIVER_TRACE_CBID_cuDeviceGetDevResource: CUpti_driver_api_trace_cbid_enum = 745;
pub const CUPTI_DRIVER_TRACE_CBID_cuCtxGetDevResource: CUpti_driver_api_trace_cbid_enum = 746;
pub const CUPTI_DRIVER_TRACE_CBID_cuGreenCtxGetDevResource: CUpti_driver_api_trace_cbid_enum = 747;
pub const CUPTI_DRIVER_TRACE_CBID_cuDevResourceGenerateDesc: CUpti_driver_api_trace_cbid_enum = 748;
pub const CUPTI_DRIVER_TRACE_CBID_cuGreenCtxRecordEvent: CUpti_driver_api_trace_cbid_enum = 749;
pub const CUPTI_DRIVER_TRACE_CBID_cuGreenCtxWaitEvent: CUpti_driver_api_trace_cbid_enum = 750;
pub const CUPTI_DRIVER_TRACE_CBID_cuDevSmResourceSplitByCount: CUpti_driver_api_trace_cbid_enum =
    751;
pub const CUPTI_DRIVER_TRACE_CBID_cuStreamGetGreenCtx: CUpti_driver_api_trace_cbid_enum = 752;
pub const CUPTI_DRIVER_TRACE_CBID_cuCtxFromGreenCtx: CUpti_driver_api_trace_cbid_enum = 753;
pub const CUPTI_DRIVER_TRACE_CBID_cuKernelGetLibrary: CUpti_driver_api_trace_cbid_enum = 754;
pub const CUPTI_DRIVER_TRACE_CBID_cuCtxRecordEvent: CUpti_driver_api_trace_cbid_enum = 755;
pub const CUPTI_DRIVER_TRACE_CBID_cuCtxWaitEvent: CUpti_driver_api_trace_cbid_enum = 756;
pub const CUPTI_DRIVER_TRACE_CBID_cuCtxCreate_v4: CUpti_driver_api_trace_cbid_enum = 757;
pub const CUPTI_DRIVER_TRACE_CBID_cuGreenCtxStreamCreate: CUpti_driver_api_trace_cbid_enum = 758;
pub const CUPTI_DRIVER_TRACE_CBID_cuStreamGetCtx_v2: CUpti_driver_api_trace_cbid_enum = 759;
pub const CUPTI_DRIVER_TRACE_CBID_cuStreamGetCtx_v2_ptsz: CUpti_driver_api_trace_cbid_enum = 760;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemBatchDecompressAsync: CUpti_driver_api_trace_cbid_enum = 761;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemBatchDecompressAsync_ptsz: CUpti_driver_api_trace_cbid_enum =
    762;
pub const CUPTI_DRIVER_TRACE_CBID_cuLogsRegisterCallback: CUpti_driver_api_trace_cbid_enum = 763;
pub const CUPTI_DRIVER_TRACE_CBID_cuLogsUnregisterCallback: CUpti_driver_api_trace_cbid_enum = 764;
pub const CUPTI_DRIVER_TRACE_CBID_cuLogsCurrent: CUpti_driver_api_trace_cbid_enum = 765;
pub const CUPTI_DRIVER_TRACE_CBID_cuLogsDumpToFile: CUpti_driver_api_trace_cbid_enum = 766;
pub const CUPTI_DRIVER_TRACE_CBID_cuLogsDumpToMemory: CUpti_driver_api_trace_cbid_enum = 767;
pub const CUPTI_DRIVER_TRACE_CBID_cuCheckpointProcessGetRestoreThreadId:
    CUpti_driver_api_trace_cbid_enum = 768;
pub const CUPTI_DRIVER_TRACE_CBID_cuCheckpointProcessGetState: CUpti_driver_api_trace_cbid_enum =
    769;
pub const CUPTI_DRIVER_TRACE_CBID_cuCheckpointProcessLock: CUpti_driver_api_trace_cbid_enum = 770;
pub const CUPTI_DRIVER_TRACE_CBID_cuCheckpointProcessCheckpoint: CUpti_driver_api_trace_cbid_enum =
    771;
pub const CUPTI_DRIVER_TRACE_CBID_cuCheckpointProcessRestore: CUpti_driver_api_trace_cbid_enum =
    772;
pub const CUPTI_DRIVER_TRACE_CBID_cuCheckpointProcessUnlock: CUpti_driver_api_trace_cbid_enum = 773;
pub const CUPTI_DRIVER_TRACE_CBID_cuStreamGetDevice: CUpti_driver_api_trace_cbid_enum = 774;
pub const CUPTI_DRIVER_TRACE_CBID_cuStreamGetDevice_ptsz: CUpti_driver_api_trace_cbid_enum = 775;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemcpyBatchAsync: CUpti_driver_api_trace_cbid_enum = 776;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemcpyBatchAsync_ptsz: CUpti_driver_api_trace_cbid_enum = 777;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemcpy3DBatchAsync: CUpti_driver_api_trace_cbid_enum = 778;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemcpy3DBatchAsync_ptsz: CUpti_driver_api_trace_cbid_enum = 779;
pub const CUPTI_DRIVER_TRACE_CBID_cuEventElapsedTime_v2: CUpti_driver_api_trace_cbid_enum = 780;
pub const CUPTI_DRIVER_TRACE_CBID_cuTensorMapEncodeIm2colWide: CUpti_driver_api_trace_cbid_enum =
    781;
pub const CUPTI_DRIVER_TRACE_CBID_cuGreenCtxGetId: CUpti_driver_api_trace_cbid_enum = 782;
pub const CUPTI_DRIVER_TRACE_CBID_cuStreamBeginCaptureToCig: CUpti_driver_api_trace_cbid_enum = 783;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemPrefetchBatchAsync: CUpti_driver_api_trace_cbid_enum = 784;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemPrefetchBatchAsync_ptsz: CUpti_driver_api_trace_cbid_enum =
    785;
pub const CUPTI_DRIVER_TRACE_CBID_reserved786: CUpti_driver_api_trace_cbid_enum = 786;
pub const CUPTI_DRIVER_TRACE_CBID_reserved787: CUpti_driver_api_trace_cbid_enum = 787;
pub const CUPTI_DRIVER_TRACE_CBID_reserved788: CUpti_driver_api_trace_cbid_enum = 788;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemDiscardBatchAsync: CUpti_driver_api_trace_cbid_enum = 789;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemDiscardBatchAsync_ptsz: CUpti_driver_api_trace_cbid_enum =
    790;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemDiscardAndPrefetchBatchAsync:
    CUpti_driver_api_trace_cbid_enum = 791;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemDiscardAndPrefetchBatchAsync_ptsz:
    CUpti_driver_api_trace_cbid_enum = 792;
pub const CUPTI_DRIVER_TRACE_CBID_reserved793: CUpti_driver_api_trace_cbid_enum = 793;
pub const CUPTI_DRIVER_TRACE_CBID_reserved794: CUpti_driver_api_trace_cbid_enum = 794;
pub const CUPTI_DRIVER_TRACE_CBID_cuCtxGetDevice_v2: CUpti_driver_api_trace_cbid_enum = 795;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemcpyBatchAsync_v2: CUpti_driver_api_trace_cbid_enum = 796;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemcpyBatchAsync_v2_ptsz: CUpti_driver_api_trace_cbid_enum =
    797;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemcpy3DBatchAsync_v2: CUpti_driver_api_trace_cbid_enum = 798;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemcpy3DBatchAsync_v2_ptsz: CUpti_driver_api_trace_cbid_enum =
    799;
pub const CUPTI_DRIVER_TRACE_CBID_cuCtxSynchronize_v2: CUpti_driver_api_trace_cbid_enum = 800;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemGetDefaultMemPool: CUpti_driver_api_trace_cbid_enum = 801;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemGetMemPool: CUpti_driver_api_trace_cbid_enum = 802;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemSetMemPool: CUpti_driver_api_trace_cbid_enum = 803;
pub const CUPTI_DRIVER_TRACE_CBID_cuDeviceGetP2PAtomicCapabilities:
    CUpti_driver_api_trace_cbid_enum = 804;
pub const CUPTI_DRIVER_TRACE_CBID_cuDeviceGetHostAtomicCapabilities:
    CUpti_driver_api_trace_cbid_enum = 805;
pub const CUPTI_DRIVER_TRACE_CBID_reserved806: CUpti_driver_api_trace_cbid_enum = 806;
pub const CUPTI_DRIVER_TRACE_CBID_cuStreamGetDevResource: CUpti_driver_api_trace_cbid_enum = 807;
pub const CUPTI_DRIVER_TRACE_CBID_cuStreamGetDevResource_ptsz: CUpti_driver_api_trace_cbid_enum =
    808;
pub const CUPTI_DRIVER_TRACE_CBID_cuGraphNodeGetContainingGraph: CUpti_driver_api_trace_cbid_enum =
    809;
pub const CUPTI_DRIVER_TRACE_CBID_cuGraphNodeGetLocalId: CUpti_driver_api_trace_cbid_enum = 810;
pub const CUPTI_DRIVER_TRACE_CBID_cuGraphNodeGetToolsId: CUpti_driver_api_trace_cbid_enum = 811;
pub const CUPTI_DRIVER_TRACE_CBID_cuGraphGetId: CUpti_driver_api_trace_cbid_enum = 812;
pub const CUPTI_DRIVER_TRACE_CBID_cuGraphExecGetId: CUpti_driver_api_trace_cbid_enum = 813;
pub const CUPTI_DRIVER_TRACE_CBID_cuStreamBeginCaptureToCig_ptsz: CUpti_driver_api_trace_cbid_enum =
    814;
pub const CUPTI_DRIVER_TRACE_CBID_cuStreamEndCaptureToCig: CUpti_driver_api_trace_cbid_enum = 815;
pub const CUPTI_DRIVER_TRACE_CBID_cuStreamEndCaptureToCig_ptsz: CUpti_driver_api_trace_cbid_enum =
    816;
pub const CUPTI_DRIVER_TRACE_CBID_reserved817: CUpti_driver_api_trace_cbid_enum = 817;
pub const CUPTI_DRIVER_TRACE_CBID_reserved818: CUpti_driver_api_trace_cbid_enum = 818;
pub const CUPTI_DRIVER_TRACE_CBID_reserved819: CUpti_driver_api_trace_cbid_enum = 819;
pub const CUPTI_DRIVER_TRACE_CBID_cuMulticastBindMem_v2: CUpti_driver_api_trace_cbid_enum = 820;
pub const CUPTI_DRIVER_TRACE_CBID_cuMulticastBindAddr_v2: CUpti_driver_api_trace_cbid_enum = 821;
pub const CUPTI_DRIVER_TRACE_CBID_cuDevSmResourceSplit: CUpti_driver_api_trace_cbid_enum = 822;
pub const CUPTI_DRIVER_TRACE_CBID_reserved823: CUpti_driver_api_trace_cbid_enum = 823;
pub const CUPTI_DRIVER_TRACE_CBID_reserved824: CUpti_driver_api_trace_cbid_enum = 824;
pub const CUPTI_DRIVER_TRACE_CBID_reserved825: CUpti_driver_api_trace_cbid_enum = 825;
pub const CUPTI_DRIVER_TRACE_CBID_reserved826: CUpti_driver_api_trace_cbid_enum = 826;
pub const CUPTI_DRIVER_TRACE_CBID_reserved827: CUpti_driver_api_trace_cbid_enum = 827;
pub const CUPTI_DRIVER_TRACE_CBID_reserved828: CUpti_driver_api_trace_cbid_enum = 828;
pub const CUPTI_DRIVER_TRACE_CBID_reserved829: CUpti_driver_api_trace_cbid_enum = 829;
pub const CUPTI_DRIVER_TRACE_CBID_reserved830: CUpti_driver_api_trace_cbid_enum = 830;
pub const CUPTI_DRIVER_TRACE_CBID_cuLaunchHostFunc_v2: CUpti_driver_api_trace_cbid_enum = 831;
pub const CUPTI_DRIVER_TRACE_CBID_cuLaunchHostFunc_v2_ptsz: CUpti_driver_api_trace_cbid_enum = 832;
pub const CUPTI_DRIVER_TRACE_CBID_reserved833: CUpti_driver_api_trace_cbid_enum = 833;
pub const CUPTI_DRIVER_TRACE_CBID_reserved834: CUpti_driver_api_trace_cbid_enum = 834;
pub const CUPTI_DRIVER_TRACE_CBID_cuFuncGetParamCount: CUpti_driver_api_trace_cbid_enum = 835;
pub const CUPTI_DRIVER_TRACE_CBID_cuKernelGetParamCount: CUpti_driver_api_trace_cbid_enum = 836;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemcpyWithAttributesAsync: CUpti_driver_api_trace_cbid_enum =
    837;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemcpyWithAttributesAsync_ptsz:
    CUpti_driver_api_trace_cbid_enum = 838;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemcpy3DWithAttributesAsync: CUpti_driver_api_trace_cbid_enum =
    839;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemcpy3DWithAttributesAsync_ptsz:
    CUpti_driver_api_trace_cbid_enum = 840;
pub const CUPTI_DRIVER_TRACE_CBID_cuGraphNodeGetParams: CUpti_driver_api_trace_cbid_enum = 841;
pub const CUPTI_DRIVER_TRACE_CBID_cuCoredumpRegisterStartCallback:
    CUpti_driver_api_trace_cbid_enum = 842;
pub const CUPTI_DRIVER_TRACE_CBID_cuCoredumpRegisterCompleteCallback:
    CUpti_driver_api_trace_cbid_enum = 843;
pub const CUPTI_DRIVER_TRACE_CBID_cuCoredumpDeregisterStartCallback:
    CUpti_driver_api_trace_cbid_enum = 844;
pub const CUPTI_DRIVER_TRACE_CBID_cuCoredumpDeregisterCompleteCallback:
    CUpti_driver_api_trace_cbid_enum = 845;
pub const CUPTI_DRIVER_TRACE_CBID_cuStreamBeginRecaptureToGraph: CUpti_driver_api_trace_cbid_enum =
    846;
pub const CUPTI_DRIVER_TRACE_CBID_cuStreamBeginRecaptureToGraph_ptsz:
    CUpti_driver_api_trace_cbid_enum = 847;
pub const CUPTI_DRIVER_TRACE_CBID_cuLogicalEndpointIdReserve: CUpti_driver_api_trace_cbid_enum =
    848;
pub const CUPTI_DRIVER_TRACE_CBID_cuLogicalEndpointIdRelease: CUpti_driver_api_trace_cbid_enum =
    849;
pub const CUPTI_DRIVER_TRACE_CBID_cuLogicalEndpointCreate: CUpti_driver_api_trace_cbid_enum = 850;
pub const CUPTI_DRIVER_TRACE_CBID_cuLogicalEndpointAddDevice: CUpti_driver_api_trace_cbid_enum =
    851;
pub const CUPTI_DRIVER_TRACE_CBID_cuLogicalEndpointDestroy: CUpti_driver_api_trace_cbid_enum = 852;
pub const CUPTI_DRIVER_TRACE_CBID_cuLogicalEndpointBindAddr: CUpti_driver_api_trace_cbid_enum = 853;
pub const CUPTI_DRIVER_TRACE_CBID_cuLogicalEndpointBindMem: CUpti_driver_api_trace_cbid_enum = 854;
pub const CUPTI_DRIVER_TRACE_CBID_cuLogicalEndpointUnbind: CUpti_driver_api_trace_cbid_enum = 855;
pub const CUPTI_DRIVER_TRACE_CBID_cuLogicalEndpointExport: CUpti_driver_api_trace_cbid_enum = 856;
pub const CUPTI_DRIVER_TRACE_CBID_cuLogicalEndpointImport: CUpti_driver_api_trace_cbid_enum = 857;
pub const CUPTI_DRIVER_TRACE_CBID_cuLogicalEndpointGetLimits: CUpti_driver_api_trace_cbid_enum =
    858;
pub const CUPTI_DRIVER_TRACE_CBID_cuLogicalEndpointQuery: CUpti_driver_api_trace_cbid_enum = 859;
pub const CUPTI_DRIVER_TRACE_CBID_cuMemGetLocationInfo: CUpti_driver_api_trace_cbid_enum = 860;
pub const CUPTI_DRIVER_TRACE_CBID_cuCheckpointOperationComplete: CUpti_driver_api_trace_cbid_enum =
    861;
pub const CUPTI_DRIVER_TRACE_CBID_reserved862: CUpti_driver_api_trace_cbid_enum = 862;
pub const CUPTI_DRIVER_TRACE_CBID_cuGraphAddNode_v3: CUpti_driver_api_trace_cbid_enum = 863;
pub const CUPTI_DRIVER_TRACE_CBID_cuGraphNodeSetParams_v2: CUpti_driver_api_trace_cbid_enum = 864;
pub const CUPTI_DRIVER_TRACE_CBID_cuDeviceGetFabricClusterUuid: CUpti_driver_api_trace_cbid_enum =
    865;
pub const CUPTI_DRIVER_TRACE_CBID_cuDeviceGetCliqueCount: CUpti_driver_api_trace_cbid_enum = 866;
pub const CUPTI_DRIVER_TRACE_CBID_cuDeviceGetCliqueInfo: CUpti_driver_api_trace_cbid_enum = 867;
pub const CUPTI_DRIVER_TRACE_CBID_SIZE: CUpti_driver_api_trace_cbid_enum = 868;
pub const CUPTI_DRIVER_TRACE_CBID_FORCE_INT: CUpti_driver_api_trace_cbid_enum = 2147483647;
pub type CUpti_driver_api_trace_cbid_enum = ::std::os::raw::c_int;
pub use self::CUpti_driver_api_trace_cbid_enum as CUpti_driver_api_trace_cbid;
pub const CUPTI_RUNTIME_TRACE_CBID_INVALID: CUpti_runtime_api_trace_cbid_enum = 0;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaDriverGetVersion_v3020: CUpti_runtime_api_trace_cbid_enum =
    1;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaRuntimeGetVersion_v3020: CUpti_runtime_api_trace_cbid_enum =
    2;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaGetDeviceCount_v3020: CUpti_runtime_api_trace_cbid_enum = 3;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaGetDeviceProperties_v3020:
    CUpti_runtime_api_trace_cbid_enum = 4;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaChooseDevice_v3020: CUpti_runtime_api_trace_cbid_enum = 5;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaGetChannelDesc_v3020: CUpti_runtime_api_trace_cbid_enum = 6;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaCreateChannelDesc_v3020: CUpti_runtime_api_trace_cbid_enum =
    7;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaConfigureCall_v3020: CUpti_runtime_api_trace_cbid_enum = 8;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaSetupArgument_v3020: CUpti_runtime_api_trace_cbid_enum = 9;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaGetLastError_v3020: CUpti_runtime_api_trace_cbid_enum = 10;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaPeekAtLastError_v3020: CUpti_runtime_api_trace_cbid_enum =
    11;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaGetErrorString_v3020: CUpti_runtime_api_trace_cbid_enum = 12;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaLaunch_v3020: CUpti_runtime_api_trace_cbid_enum = 13;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaFuncSetCacheConfig_v3020: CUpti_runtime_api_trace_cbid_enum =
    14;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaFuncGetAttributes_v3020: CUpti_runtime_api_trace_cbid_enum =
    15;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaSetDevice_v3020: CUpti_runtime_api_trace_cbid_enum = 16;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaGetDevice_v3020: CUpti_runtime_api_trace_cbid_enum = 17;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaSetValidDevices_v3020: CUpti_runtime_api_trace_cbid_enum =
    18;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaSetDeviceFlags_v3020: CUpti_runtime_api_trace_cbid_enum = 19;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaMalloc_v3020: CUpti_runtime_api_trace_cbid_enum = 20;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaMallocPitch_v3020: CUpti_runtime_api_trace_cbid_enum = 21;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaFree_v3020: CUpti_runtime_api_trace_cbid_enum = 22;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaMallocArray_v3020: CUpti_runtime_api_trace_cbid_enum = 23;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaFreeArray_v3020: CUpti_runtime_api_trace_cbid_enum = 24;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaMallocHost_v3020: CUpti_runtime_api_trace_cbid_enum = 25;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaFreeHost_v3020: CUpti_runtime_api_trace_cbid_enum = 26;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaHostAlloc_v3020: CUpti_runtime_api_trace_cbid_enum = 27;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaHostGetDevicePointer_v3020:
    CUpti_runtime_api_trace_cbid_enum = 28;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaHostGetFlags_v3020: CUpti_runtime_api_trace_cbid_enum = 29;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaMemGetInfo_v3020: CUpti_runtime_api_trace_cbid_enum = 30;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaMemcpy_v3020: CUpti_runtime_api_trace_cbid_enum = 31;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaMemcpy2D_v3020: CUpti_runtime_api_trace_cbid_enum = 32;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaMemcpyToArray_v3020: CUpti_runtime_api_trace_cbid_enum = 33;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaMemcpy2DToArray_v3020: CUpti_runtime_api_trace_cbid_enum =
    34;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaMemcpyFromArray_v3020: CUpti_runtime_api_trace_cbid_enum =
    35;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaMemcpy2DFromArray_v3020: CUpti_runtime_api_trace_cbid_enum =
    36;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaMemcpyArrayToArray_v3020: CUpti_runtime_api_trace_cbid_enum =
    37;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaMemcpy2DArrayToArray_v3020:
    CUpti_runtime_api_trace_cbid_enum = 38;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaMemcpyToSymbol_v3020: CUpti_runtime_api_trace_cbid_enum = 39;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaMemcpyFromSymbol_v3020: CUpti_runtime_api_trace_cbid_enum =
    40;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaMemcpyAsync_v3020: CUpti_runtime_api_trace_cbid_enum = 41;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaMemcpyToArrayAsync_v3020: CUpti_runtime_api_trace_cbid_enum =
    42;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaMemcpyFromArrayAsync_v3020:
    CUpti_runtime_api_trace_cbid_enum = 43;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaMemcpy2DAsync_v3020: CUpti_runtime_api_trace_cbid_enum = 44;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaMemcpy2DToArrayAsync_v3020:
    CUpti_runtime_api_trace_cbid_enum = 45;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaMemcpy2DFromArrayAsync_v3020:
    CUpti_runtime_api_trace_cbid_enum = 46;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaMemcpyToSymbolAsync_v3020:
    CUpti_runtime_api_trace_cbid_enum = 47;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaMemcpyFromSymbolAsync_v3020:
    CUpti_runtime_api_trace_cbid_enum = 48;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaMemset_v3020: CUpti_runtime_api_trace_cbid_enum = 49;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaMemset2D_v3020: CUpti_runtime_api_trace_cbid_enum = 50;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaMemsetAsync_v3020: CUpti_runtime_api_trace_cbid_enum = 51;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaMemset2DAsync_v3020: CUpti_runtime_api_trace_cbid_enum = 52;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaGetSymbolAddress_v3020: CUpti_runtime_api_trace_cbid_enum =
    53;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaGetSymbolSize_v3020: CUpti_runtime_api_trace_cbid_enum = 54;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaBindTexture_v3020: CUpti_runtime_api_trace_cbid_enum = 55;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaBindTexture2D_v3020: CUpti_runtime_api_trace_cbid_enum = 56;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaBindTextureToArray_v3020: CUpti_runtime_api_trace_cbid_enum =
    57;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaUnbindTexture_v3020: CUpti_runtime_api_trace_cbid_enum = 58;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaGetTextureAlignmentOffset_v3020:
    CUpti_runtime_api_trace_cbid_enum = 59;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaGetTextureReference_v3020:
    CUpti_runtime_api_trace_cbid_enum = 60;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaBindSurfaceToArray_v3020: CUpti_runtime_api_trace_cbid_enum =
    61;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaGetSurfaceReference_v3020:
    CUpti_runtime_api_trace_cbid_enum = 62;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaGLSetGLDevice_v3020: CUpti_runtime_api_trace_cbid_enum = 63;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaGLRegisterBufferObject_v3020:
    CUpti_runtime_api_trace_cbid_enum = 64;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaGLMapBufferObject_v3020: CUpti_runtime_api_trace_cbid_enum =
    65;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaGLUnmapBufferObject_v3020:
    CUpti_runtime_api_trace_cbid_enum = 66;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaGLUnregisterBufferObject_v3020:
    CUpti_runtime_api_trace_cbid_enum = 67;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaGLSetBufferObjectMapFlags_v3020:
    CUpti_runtime_api_trace_cbid_enum = 68;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaGLMapBufferObjectAsync_v3020:
    CUpti_runtime_api_trace_cbid_enum = 69;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaGLUnmapBufferObjectAsync_v3020:
    CUpti_runtime_api_trace_cbid_enum = 70;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaWGLGetDevice_v3020: CUpti_runtime_api_trace_cbid_enum = 71;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaGraphicsGLRegisterImage_v3020:
    CUpti_runtime_api_trace_cbid_enum = 72;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaGraphicsGLRegisterBuffer_v3020:
    CUpti_runtime_api_trace_cbid_enum = 73;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaGraphicsUnregisterResource_v3020:
    CUpti_runtime_api_trace_cbid_enum = 74;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaGraphicsResourceSetMapFlags_v3020:
    CUpti_runtime_api_trace_cbid_enum = 75;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaGraphicsMapResources_v3020:
    CUpti_runtime_api_trace_cbid_enum = 76;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaGraphicsUnmapResources_v3020:
    CUpti_runtime_api_trace_cbid_enum = 77;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaGraphicsResourceGetMappedPointer_v3020:
    CUpti_runtime_api_trace_cbid_enum = 78;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaGraphicsSubResourceGetMappedArray_v3020:
    CUpti_runtime_api_trace_cbid_enum = 79;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaVDPAUGetDevice_v3020: CUpti_runtime_api_trace_cbid_enum = 80;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaVDPAUSetVDPAUDevice_v3020:
    CUpti_runtime_api_trace_cbid_enum = 81;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaGraphicsVDPAURegisterVideoSurface_v3020:
    CUpti_runtime_api_trace_cbid_enum = 82;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaGraphicsVDPAURegisterOutputSurface_v3020:
    CUpti_runtime_api_trace_cbid_enum = 83;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaD3D11GetDevice_v3020: CUpti_runtime_api_trace_cbid_enum = 84;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaD3D11GetDevices_v3020: CUpti_runtime_api_trace_cbid_enum =
    85;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaD3D11SetDirect3DDevice_v3020:
    CUpti_runtime_api_trace_cbid_enum = 86;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaGraphicsD3D11RegisterResource_v3020:
    CUpti_runtime_api_trace_cbid_enum = 87;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaD3D10GetDevice_v3020: CUpti_runtime_api_trace_cbid_enum = 88;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaD3D10GetDevices_v3020: CUpti_runtime_api_trace_cbid_enum =
    89;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaD3D10SetDirect3DDevice_v3020:
    CUpti_runtime_api_trace_cbid_enum = 90;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaGraphicsD3D10RegisterResource_v3020:
    CUpti_runtime_api_trace_cbid_enum = 91;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaD3D10RegisterResource_v3020:
    CUpti_runtime_api_trace_cbid_enum = 92;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaD3D10UnregisterResource_v3020:
    CUpti_runtime_api_trace_cbid_enum = 93;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaD3D10MapResources_v3020: CUpti_runtime_api_trace_cbid_enum =
    94;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaD3D10UnmapResources_v3020:
    CUpti_runtime_api_trace_cbid_enum = 95;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaD3D10ResourceSetMapFlags_v3020:
    CUpti_runtime_api_trace_cbid_enum = 96;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaD3D10ResourceGetSurfaceDimensions_v3020:
    CUpti_runtime_api_trace_cbid_enum = 97;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaD3D10ResourceGetMappedArray_v3020:
    CUpti_runtime_api_trace_cbid_enum = 98;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaD3D10ResourceGetMappedPointer_v3020:
    CUpti_runtime_api_trace_cbid_enum = 99;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaD3D10ResourceGetMappedSize_v3020:
    CUpti_runtime_api_trace_cbid_enum = 100;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaD3D10ResourceGetMappedPitch_v3020:
    CUpti_runtime_api_trace_cbid_enum = 101;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaD3D9GetDevice_v3020: CUpti_runtime_api_trace_cbid_enum = 102;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaD3D9GetDevices_v3020: CUpti_runtime_api_trace_cbid_enum =
    103;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaD3D9SetDirect3DDevice_v3020:
    CUpti_runtime_api_trace_cbid_enum = 104;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaD3D9GetDirect3DDevice_v3020:
    CUpti_runtime_api_trace_cbid_enum = 105;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaGraphicsD3D9RegisterResource_v3020:
    CUpti_runtime_api_trace_cbid_enum = 106;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaD3D9RegisterResource_v3020:
    CUpti_runtime_api_trace_cbid_enum = 107;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaD3D9UnregisterResource_v3020:
    CUpti_runtime_api_trace_cbid_enum = 108;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaD3D9MapResources_v3020: CUpti_runtime_api_trace_cbid_enum =
    109;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaD3D9UnmapResources_v3020: CUpti_runtime_api_trace_cbid_enum =
    110;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaD3D9ResourceSetMapFlags_v3020:
    CUpti_runtime_api_trace_cbid_enum = 111;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaD3D9ResourceGetSurfaceDimensions_v3020:
    CUpti_runtime_api_trace_cbid_enum = 112;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaD3D9ResourceGetMappedArray_v3020:
    CUpti_runtime_api_trace_cbid_enum = 113;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaD3D9ResourceGetMappedPointer_v3020:
    CUpti_runtime_api_trace_cbid_enum = 114;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaD3D9ResourceGetMappedSize_v3020:
    CUpti_runtime_api_trace_cbid_enum = 115;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaD3D9ResourceGetMappedPitch_v3020:
    CUpti_runtime_api_trace_cbid_enum = 116;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaD3D9Begin_v3020: CUpti_runtime_api_trace_cbid_enum = 117;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaD3D9End_v3020: CUpti_runtime_api_trace_cbid_enum = 118;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaD3D9RegisterVertexBuffer_v3020:
    CUpti_runtime_api_trace_cbid_enum = 119;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaD3D9UnregisterVertexBuffer_v3020:
    CUpti_runtime_api_trace_cbid_enum = 120;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaD3D9MapVertexBuffer_v3020:
    CUpti_runtime_api_trace_cbid_enum = 121;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaD3D9UnmapVertexBuffer_v3020:
    CUpti_runtime_api_trace_cbid_enum = 122;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaThreadExit_v3020: CUpti_runtime_api_trace_cbid_enum = 123;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaSetDoubleForDevice_v3020: CUpti_runtime_api_trace_cbid_enum =
    124;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaSetDoubleForHost_v3020: CUpti_runtime_api_trace_cbid_enum =
    125;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaThreadSynchronize_v3020: CUpti_runtime_api_trace_cbid_enum =
    126;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaThreadGetLimit_v3020: CUpti_runtime_api_trace_cbid_enum =
    127;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaThreadSetLimit_v3020: CUpti_runtime_api_trace_cbid_enum =
    128;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaStreamCreate_v3020: CUpti_runtime_api_trace_cbid_enum = 129;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaStreamDestroy_v3020: CUpti_runtime_api_trace_cbid_enum = 130;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaStreamSynchronize_v3020: CUpti_runtime_api_trace_cbid_enum =
    131;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaStreamQuery_v3020: CUpti_runtime_api_trace_cbid_enum = 132;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaEventCreate_v3020: CUpti_runtime_api_trace_cbid_enum = 133;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaEventCreateWithFlags_v3020:
    CUpti_runtime_api_trace_cbid_enum = 134;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaEventRecord_v3020: CUpti_runtime_api_trace_cbid_enum = 135;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaEventDestroy_v3020: CUpti_runtime_api_trace_cbid_enum = 136;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaEventSynchronize_v3020: CUpti_runtime_api_trace_cbid_enum =
    137;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaEventQuery_v3020: CUpti_runtime_api_trace_cbid_enum = 138;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaEventElapsedTime_v3020: CUpti_runtime_api_trace_cbid_enum =
    139;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaMalloc3D_v3020: CUpti_runtime_api_trace_cbid_enum = 140;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaMalloc3DArray_v3020: CUpti_runtime_api_trace_cbid_enum = 141;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaMemset3D_v3020: CUpti_runtime_api_trace_cbid_enum = 142;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaMemset3DAsync_v3020: CUpti_runtime_api_trace_cbid_enum = 143;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaMemcpy3D_v3020: CUpti_runtime_api_trace_cbid_enum = 144;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaMemcpy3DAsync_v3020: CUpti_runtime_api_trace_cbid_enum = 145;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaThreadSetCacheConfig_v3020:
    CUpti_runtime_api_trace_cbid_enum = 146;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaStreamWaitEvent_v3020: CUpti_runtime_api_trace_cbid_enum =
    147;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaD3D11GetDirect3DDevice_v3020:
    CUpti_runtime_api_trace_cbid_enum = 148;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaD3D10GetDirect3DDevice_v3020:
    CUpti_runtime_api_trace_cbid_enum = 149;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaThreadGetCacheConfig_v3020:
    CUpti_runtime_api_trace_cbid_enum = 150;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaPointerGetAttributes_v4000:
    CUpti_runtime_api_trace_cbid_enum = 151;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaHostRegister_v4000: CUpti_runtime_api_trace_cbid_enum = 152;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaHostUnregister_v4000: CUpti_runtime_api_trace_cbid_enum =
    153;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaDeviceCanAccessPeer_v4000:
    CUpti_runtime_api_trace_cbid_enum = 154;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaDeviceEnablePeerAccess_v4000:
    CUpti_runtime_api_trace_cbid_enum = 155;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaDeviceDisablePeerAccess_v4000:
    CUpti_runtime_api_trace_cbid_enum = 156;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaPeerRegister_v4000: CUpti_runtime_api_trace_cbid_enum = 157;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaPeerUnregister_v4000: CUpti_runtime_api_trace_cbid_enum =
    158;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaPeerGetDevicePointer_v4000:
    CUpti_runtime_api_trace_cbid_enum = 159;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaMemcpyPeer_v4000: CUpti_runtime_api_trace_cbid_enum = 160;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaMemcpyPeerAsync_v4000: CUpti_runtime_api_trace_cbid_enum =
    161;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaMemcpy3DPeer_v4000: CUpti_runtime_api_trace_cbid_enum = 162;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaMemcpy3DPeerAsync_v4000: CUpti_runtime_api_trace_cbid_enum =
    163;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaDeviceReset_v3020: CUpti_runtime_api_trace_cbid_enum = 164;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaDeviceSynchronize_v3020: CUpti_runtime_api_trace_cbid_enum =
    165;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaDeviceGetLimit_v3020: CUpti_runtime_api_trace_cbid_enum =
    166;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaDeviceSetLimit_v3020: CUpti_runtime_api_trace_cbid_enum =
    167;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaDeviceGetCacheConfig_v3020:
    CUpti_runtime_api_trace_cbid_enum = 168;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaDeviceSetCacheConfig_v3020:
    CUpti_runtime_api_trace_cbid_enum = 169;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaProfilerInitialize_v4000: CUpti_runtime_api_trace_cbid_enum =
    170;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaProfilerStart_v4000: CUpti_runtime_api_trace_cbid_enum = 171;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaProfilerStop_v4000: CUpti_runtime_api_trace_cbid_enum = 172;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaDeviceGetByPCIBusId_v4010:
    CUpti_runtime_api_trace_cbid_enum = 173;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaDeviceGetPCIBusId_v4010: CUpti_runtime_api_trace_cbid_enum =
    174;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaGLGetDevices_v4010: CUpti_runtime_api_trace_cbid_enum = 175;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaIpcGetEventHandle_v4010: CUpti_runtime_api_trace_cbid_enum =
    176;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaIpcOpenEventHandle_v4010: CUpti_runtime_api_trace_cbid_enum =
    177;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaIpcGetMemHandle_v4010: CUpti_runtime_api_trace_cbid_enum =
    178;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaIpcOpenMemHandle_v4010: CUpti_runtime_api_trace_cbid_enum =
    179;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaIpcCloseMemHandle_v4010: CUpti_runtime_api_trace_cbid_enum =
    180;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaArrayGetInfo_v4010: CUpti_runtime_api_trace_cbid_enum = 181;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaFuncSetSharedMemConfig_v4020:
    CUpti_runtime_api_trace_cbid_enum = 182;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaDeviceGetSharedMemConfig_v4020:
    CUpti_runtime_api_trace_cbid_enum = 183;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaDeviceSetSharedMemConfig_v4020:
    CUpti_runtime_api_trace_cbid_enum = 184;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaCreateTextureObject_v5000:
    CUpti_runtime_api_trace_cbid_enum = 185;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaDestroyTextureObject_v5000:
    CUpti_runtime_api_trace_cbid_enum = 186;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaGetTextureObjectResourceDesc_v5000:
    CUpti_runtime_api_trace_cbid_enum = 187;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaGetTextureObjectTextureDesc_v5000:
    CUpti_runtime_api_trace_cbid_enum = 188;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaCreateSurfaceObject_v5000:
    CUpti_runtime_api_trace_cbid_enum = 189;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaDestroySurfaceObject_v5000:
    CUpti_runtime_api_trace_cbid_enum = 190;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaGetSurfaceObjectResourceDesc_v5000:
    CUpti_runtime_api_trace_cbid_enum = 191;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaMallocMipmappedArray_v5000:
    CUpti_runtime_api_trace_cbid_enum = 192;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaGetMipmappedArrayLevel_v5000:
    CUpti_runtime_api_trace_cbid_enum = 193;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaFreeMipmappedArray_v5000: CUpti_runtime_api_trace_cbid_enum =
    194;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaBindTextureToMipmappedArray_v5000:
    CUpti_runtime_api_trace_cbid_enum = 195;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaGraphicsResourceGetMappedMipmappedArray_v5000:
    CUpti_runtime_api_trace_cbid_enum = 196;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaStreamAddCallback_v5000: CUpti_runtime_api_trace_cbid_enum =
    197;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaStreamCreateWithFlags_v5000:
    CUpti_runtime_api_trace_cbid_enum = 198;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaGetTextureObjectResourceViewDesc_v5000:
    CUpti_runtime_api_trace_cbid_enum = 199;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaDeviceGetAttribute_v5000: CUpti_runtime_api_trace_cbid_enum =
    200;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaStreamDestroy_v5050: CUpti_runtime_api_trace_cbid_enum = 201;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaStreamCreateWithPriority_v5050:
    CUpti_runtime_api_trace_cbid_enum = 202;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaStreamGetPriority_v5050: CUpti_runtime_api_trace_cbid_enum =
    203;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaStreamGetFlags_v5050: CUpti_runtime_api_trace_cbid_enum =
    204;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaDeviceGetStreamPriorityRange_v5050:
    CUpti_runtime_api_trace_cbid_enum = 205;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaMallocManaged_v6000: CUpti_runtime_api_trace_cbid_enum = 206;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaOccupancyMaxActiveBlocksPerMultiprocessor_v6000:
    CUpti_runtime_api_trace_cbid_enum = 207;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaStreamAttachMemAsync_v6000:
    CUpti_runtime_api_trace_cbid_enum = 208;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaGetErrorName_v6050: CUpti_runtime_api_trace_cbid_enum = 209;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaOccupancyMaxActiveBlocksPerMultiprocessor_v6050:
    CUpti_runtime_api_trace_cbid_enum = 210;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaLaunchKernel_v7000: CUpti_runtime_api_trace_cbid_enum = 211;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaGetDeviceFlags_v7000: CUpti_runtime_api_trace_cbid_enum =
    212;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaLaunch_ptsz_v7000: CUpti_runtime_api_trace_cbid_enum = 213;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaLaunchKernel_ptsz_v7000: CUpti_runtime_api_trace_cbid_enum =
    214;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaMemcpy_ptds_v7000: CUpti_runtime_api_trace_cbid_enum = 215;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaMemcpy2D_ptds_v7000: CUpti_runtime_api_trace_cbid_enum = 216;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaMemcpyToArray_ptds_v7000: CUpti_runtime_api_trace_cbid_enum =
    217;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaMemcpy2DToArray_ptds_v7000:
    CUpti_runtime_api_trace_cbid_enum = 218;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaMemcpyFromArray_ptds_v7000:
    CUpti_runtime_api_trace_cbid_enum = 219;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaMemcpy2DFromArray_ptds_v7000:
    CUpti_runtime_api_trace_cbid_enum = 220;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaMemcpyArrayToArray_ptds_v7000:
    CUpti_runtime_api_trace_cbid_enum = 221;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaMemcpy2DArrayToArray_ptds_v7000:
    CUpti_runtime_api_trace_cbid_enum = 222;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaMemcpyToSymbol_ptds_v7000:
    CUpti_runtime_api_trace_cbid_enum = 223;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaMemcpyFromSymbol_ptds_v7000:
    CUpti_runtime_api_trace_cbid_enum = 224;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaMemcpyAsync_ptsz_v7000: CUpti_runtime_api_trace_cbid_enum =
    225;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaMemcpyToArrayAsync_ptsz_v7000:
    CUpti_runtime_api_trace_cbid_enum = 226;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaMemcpyFromArrayAsync_ptsz_v7000:
    CUpti_runtime_api_trace_cbid_enum = 227;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaMemcpy2DAsync_ptsz_v7000: CUpti_runtime_api_trace_cbid_enum =
    228;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaMemcpy2DToArrayAsync_ptsz_v7000:
    CUpti_runtime_api_trace_cbid_enum = 229;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaMemcpy2DFromArrayAsync_ptsz_v7000:
    CUpti_runtime_api_trace_cbid_enum = 230;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaMemcpyToSymbolAsync_ptsz_v7000:
    CUpti_runtime_api_trace_cbid_enum = 231;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaMemcpyFromSymbolAsync_ptsz_v7000:
    CUpti_runtime_api_trace_cbid_enum = 232;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaMemset_ptds_v7000: CUpti_runtime_api_trace_cbid_enum = 233;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaMemset2D_ptds_v7000: CUpti_runtime_api_trace_cbid_enum = 234;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaMemsetAsync_ptsz_v7000: CUpti_runtime_api_trace_cbid_enum =
    235;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaMemset2DAsync_ptsz_v7000: CUpti_runtime_api_trace_cbid_enum =
    236;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaStreamGetPriority_ptsz_v7000:
    CUpti_runtime_api_trace_cbid_enum = 237;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaStreamGetFlags_ptsz_v7000:
    CUpti_runtime_api_trace_cbid_enum = 238;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaStreamSynchronize_ptsz_v7000:
    CUpti_runtime_api_trace_cbid_enum = 239;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaStreamQuery_ptsz_v7000: CUpti_runtime_api_trace_cbid_enum =
    240;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaStreamAttachMemAsync_ptsz_v7000:
    CUpti_runtime_api_trace_cbid_enum = 241;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaEventRecord_ptsz_v7000: CUpti_runtime_api_trace_cbid_enum =
    242;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaMemset3D_ptds_v7000: CUpti_runtime_api_trace_cbid_enum = 243;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaMemset3DAsync_ptsz_v7000: CUpti_runtime_api_trace_cbid_enum =
    244;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaMemcpy3D_ptds_v7000: CUpti_runtime_api_trace_cbid_enum = 245;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaMemcpy3DAsync_ptsz_v7000: CUpti_runtime_api_trace_cbid_enum =
    246;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaStreamWaitEvent_ptsz_v7000:
    CUpti_runtime_api_trace_cbid_enum = 247;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaStreamAddCallback_ptsz_v7000:
    CUpti_runtime_api_trace_cbid_enum = 248;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaMemcpy3DPeer_ptds_v7000: CUpti_runtime_api_trace_cbid_enum =
    249;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaMemcpy3DPeerAsync_ptsz_v7000:
    CUpti_runtime_api_trace_cbid_enum = 250;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags_v7000:
    CUpti_runtime_api_trace_cbid_enum = 251;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaMemPrefetchAsync_v8000: CUpti_runtime_api_trace_cbid_enum =
    252;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaMemPrefetchAsync_ptsz_v8000:
    CUpti_runtime_api_trace_cbid_enum = 253;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaMemAdvise_v8000: CUpti_runtime_api_trace_cbid_enum = 254;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaDeviceGetP2PAttribute_v8000:
    CUpti_runtime_api_trace_cbid_enum = 255;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaGraphicsEGLRegisterImage_v7000:
    CUpti_runtime_api_trace_cbid_enum = 256;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaEGLStreamConsumerConnect_v7000:
    CUpti_runtime_api_trace_cbid_enum = 257;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaEGLStreamConsumerDisconnect_v7000:
    CUpti_runtime_api_trace_cbid_enum = 258;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaEGLStreamConsumerAcquireFrame_v7000:
    CUpti_runtime_api_trace_cbid_enum = 259;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaEGLStreamConsumerReleaseFrame_v7000:
    CUpti_runtime_api_trace_cbid_enum = 260;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaEGLStreamProducerConnect_v7000:
    CUpti_runtime_api_trace_cbid_enum = 261;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaEGLStreamProducerDisconnect_v7000:
    CUpti_runtime_api_trace_cbid_enum = 262;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaEGLStreamProducerPresentFrame_v7000:
    CUpti_runtime_api_trace_cbid_enum = 263;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaEGLStreamProducerReturnFrame_v7000:
    CUpti_runtime_api_trace_cbid_enum = 264;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaGraphicsResourceGetMappedEglFrame_v7000:
    CUpti_runtime_api_trace_cbid_enum = 265;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaMemRangeGetAttribute_v8000:
    CUpti_runtime_api_trace_cbid_enum = 266;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaMemRangeGetAttributes_v8000:
    CUpti_runtime_api_trace_cbid_enum = 267;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaEGLStreamConsumerConnectWithFlags_v7000:
    CUpti_runtime_api_trace_cbid_enum = 268;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaLaunchCooperativeKernel_v9000:
    CUpti_runtime_api_trace_cbid_enum = 269;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaLaunchCooperativeKernel_ptsz_v9000:
    CUpti_runtime_api_trace_cbid_enum = 270;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaEventCreateFromEGLSync_v9000:
    CUpti_runtime_api_trace_cbid_enum = 271;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaLaunchCooperativeKernelMultiDevice_v9000:
    CUpti_runtime_api_trace_cbid_enum = 272;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaFuncSetAttribute_v9000: CUpti_runtime_api_trace_cbid_enum =
    273;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaImportExternalMemory_v10000:
    CUpti_runtime_api_trace_cbid_enum = 274;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaExternalMemoryGetMappedBuffer_v10000:
    CUpti_runtime_api_trace_cbid_enum = 275;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaExternalMemoryGetMappedMipmappedArray_v10000:
    CUpti_runtime_api_trace_cbid_enum = 276;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaDestroyExternalMemory_v10000:
    CUpti_runtime_api_trace_cbid_enum = 277;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaImportExternalSemaphore_v10000:
    CUpti_runtime_api_trace_cbid_enum = 278;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaSignalExternalSemaphoresAsync_v10000:
    CUpti_runtime_api_trace_cbid_enum = 279;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaSignalExternalSemaphoresAsync_ptsz_v10000:
    CUpti_runtime_api_trace_cbid_enum = 280;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaWaitExternalSemaphoresAsync_v10000:
    CUpti_runtime_api_trace_cbid_enum = 281;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaWaitExternalSemaphoresAsync_ptsz_v10000:
    CUpti_runtime_api_trace_cbid_enum = 282;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaDestroyExternalSemaphore_v10000:
    CUpti_runtime_api_trace_cbid_enum = 283;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaLaunchHostFunc_v10000: CUpti_runtime_api_trace_cbid_enum =
    284;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaLaunchHostFunc_ptsz_v10000:
    CUpti_runtime_api_trace_cbid_enum = 285;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaGraphCreate_v10000: CUpti_runtime_api_trace_cbid_enum = 286;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaGraphKernelNodeGetParams_v10000:
    CUpti_runtime_api_trace_cbid_enum = 287;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaGraphKernelNodeSetParams_v10000:
    CUpti_runtime_api_trace_cbid_enum = 288;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaGraphAddKernelNode_v10000:
    CUpti_runtime_api_trace_cbid_enum = 289;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaGraphAddMemcpyNode_v10000:
    CUpti_runtime_api_trace_cbid_enum = 290;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaGraphMemcpyNodeGetParams_v10000:
    CUpti_runtime_api_trace_cbid_enum = 291;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaGraphMemcpyNodeSetParams_v10000:
    CUpti_runtime_api_trace_cbid_enum = 292;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaGraphAddMemsetNode_v10000:
    CUpti_runtime_api_trace_cbid_enum = 293;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaGraphMemsetNodeGetParams_v10000:
    CUpti_runtime_api_trace_cbid_enum = 294;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaGraphMemsetNodeSetParams_v10000:
    CUpti_runtime_api_trace_cbid_enum = 295;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaGraphAddHostNode_v10000: CUpti_runtime_api_trace_cbid_enum =
    296;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaGraphHostNodeGetParams_v10000:
    CUpti_runtime_api_trace_cbid_enum = 297;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaGraphAddChildGraphNode_v10000:
    CUpti_runtime_api_trace_cbid_enum = 298;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaGraphChildGraphNodeGetGraph_v10000:
    CUpti_runtime_api_trace_cbid_enum = 299;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaGraphAddEmptyNode_v10000: CUpti_runtime_api_trace_cbid_enum =
    300;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaGraphClone_v10000: CUpti_runtime_api_trace_cbid_enum = 301;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaGraphNodeFindInClone_v10000:
    CUpti_runtime_api_trace_cbid_enum = 302;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaGraphNodeGetType_v10000: CUpti_runtime_api_trace_cbid_enum =
    303;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaGraphGetRootNodes_v10000: CUpti_runtime_api_trace_cbid_enum =
    304;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaGraphNodeGetDependencies_v10000:
    CUpti_runtime_api_trace_cbid_enum = 305;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaGraphNodeGetDependentNodes_v10000:
    CUpti_runtime_api_trace_cbid_enum = 306;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaGraphAddDependencies_v10000:
    CUpti_runtime_api_trace_cbid_enum = 307;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaGraphRemoveDependencies_v10000:
    CUpti_runtime_api_trace_cbid_enum = 308;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaGraphDestroyNode_v10000: CUpti_runtime_api_trace_cbid_enum =
    309;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaGraphInstantiate_v10000: CUpti_runtime_api_trace_cbid_enum =
    310;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaGraphLaunch_v10000: CUpti_runtime_api_trace_cbid_enum = 311;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaGraphLaunch_ptsz_v10000: CUpti_runtime_api_trace_cbid_enum =
    312;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaGraphExecDestroy_v10000: CUpti_runtime_api_trace_cbid_enum =
    313;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaGraphDestroy_v10000: CUpti_runtime_api_trace_cbid_enum = 314;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaStreamBeginCapture_v10000:
    CUpti_runtime_api_trace_cbid_enum = 315;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaStreamBeginCapture_ptsz_v10000:
    CUpti_runtime_api_trace_cbid_enum = 316;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaStreamIsCapturing_v10000: CUpti_runtime_api_trace_cbid_enum =
    317;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaStreamIsCapturing_ptsz_v10000:
    CUpti_runtime_api_trace_cbid_enum = 318;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaStreamEndCapture_v10000: CUpti_runtime_api_trace_cbid_enum =
    319;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaStreamEndCapture_ptsz_v10000:
    CUpti_runtime_api_trace_cbid_enum = 320;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaGraphHostNodeSetParams_v10000:
    CUpti_runtime_api_trace_cbid_enum = 321;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaGraphGetNodes_v10000: CUpti_runtime_api_trace_cbid_enum =
    322;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaGraphGetEdges_v10000: CUpti_runtime_api_trace_cbid_enum =
    323;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaStreamGetCaptureInfo_v10010:
    CUpti_runtime_api_trace_cbid_enum = 324;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaStreamGetCaptureInfo_ptsz_v10010:
    CUpti_runtime_api_trace_cbid_enum = 325;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaGraphExecKernelNodeSetParams_v10010:
    CUpti_runtime_api_trace_cbid_enum = 326;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaThreadExchangeStreamCaptureMode_v10010:
    CUpti_runtime_api_trace_cbid_enum = 327;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaDeviceGetNvSciSyncAttributes_v10020:
    CUpti_runtime_api_trace_cbid_enum = 328;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaOccupancyAvailableDynamicSMemPerBlock_v10200:
    CUpti_runtime_api_trace_cbid_enum = 329;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaStreamSetFlags_v10200: CUpti_runtime_api_trace_cbid_enum =
    330;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaStreamSetFlags_ptsz_v10200:
    CUpti_runtime_api_trace_cbid_enum = 331;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaGraphExecMemcpyNodeSetParams_v10020:
    CUpti_runtime_api_trace_cbid_enum = 332;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaGraphExecMemsetNodeSetParams_v10020:
    CUpti_runtime_api_trace_cbid_enum = 333;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaGraphExecHostNodeSetParams_v10020:
    CUpti_runtime_api_trace_cbid_enum = 334;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaGraphExecUpdate_v10020: CUpti_runtime_api_trace_cbid_enum =
    335;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaGetFuncBySymbol_v11000: CUpti_runtime_api_trace_cbid_enum =
    336;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaCtxResetPersistingL2Cache_v11000:
    CUpti_runtime_api_trace_cbid_enum = 337;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaGraphKernelNodeCopyAttributes_v11000:
    CUpti_runtime_api_trace_cbid_enum = 338;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaGraphKernelNodeGetAttribute_v11000:
    CUpti_runtime_api_trace_cbid_enum = 339;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaGraphKernelNodeSetAttribute_v11000:
    CUpti_runtime_api_trace_cbid_enum = 340;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaStreamCopyAttributes_v11000:
    CUpti_runtime_api_trace_cbid_enum = 341;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaStreamCopyAttributes_ptsz_v11000:
    CUpti_runtime_api_trace_cbid_enum = 342;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaStreamGetAttribute_v11000:
    CUpti_runtime_api_trace_cbid_enum = 343;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaStreamGetAttribute_ptsz_v11000:
    CUpti_runtime_api_trace_cbid_enum = 344;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaStreamSetAttribute_v11000:
    CUpti_runtime_api_trace_cbid_enum = 345;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaStreamSetAttribute_ptsz_v11000:
    CUpti_runtime_api_trace_cbid_enum = 346;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaDeviceGetTexture1DLinearMaxWidth_v11010:
    CUpti_runtime_api_trace_cbid_enum = 347;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaGraphUpload_v10000: CUpti_runtime_api_trace_cbid_enum = 348;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaGraphUpload_ptsz_v10000: CUpti_runtime_api_trace_cbid_enum =
    349;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaGraphAddMemcpyNodeToSymbol_v11010:
    CUpti_runtime_api_trace_cbid_enum = 350;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaGraphAddMemcpyNodeFromSymbol_v11010:
    CUpti_runtime_api_trace_cbid_enum = 351;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaGraphAddMemcpyNode1D_v11010:
    CUpti_runtime_api_trace_cbid_enum = 352;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaGraphMemcpyNodeSetParamsToSymbol_v11010:
    CUpti_runtime_api_trace_cbid_enum = 353;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaGraphMemcpyNodeSetParamsFromSymbol_v11010:
    CUpti_runtime_api_trace_cbid_enum = 354;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaGraphMemcpyNodeSetParams1D_v11010:
    CUpti_runtime_api_trace_cbid_enum = 355;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaGraphExecMemcpyNodeSetParamsToSymbol_v11010:
    CUpti_runtime_api_trace_cbid_enum = 356;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaGraphExecMemcpyNodeSetParamsFromSymbol_v11010:
    CUpti_runtime_api_trace_cbid_enum = 357;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaGraphExecMemcpyNodeSetParams1D_v11010:
    CUpti_runtime_api_trace_cbid_enum = 358;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaArrayGetSparseProperties_v11010:
    CUpti_runtime_api_trace_cbid_enum = 359;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaMipmappedArrayGetSparseProperties_v11010:
    CUpti_runtime_api_trace_cbid_enum = 360;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaGraphExecChildGraphNodeSetParams_v11010:
    CUpti_runtime_api_trace_cbid_enum = 361;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaGraphAddEventRecordNode_v11010:
    CUpti_runtime_api_trace_cbid_enum = 362;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaGraphEventRecordNodeGetEvent_v11010:
    CUpti_runtime_api_trace_cbid_enum = 363;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaGraphEventRecordNodeSetEvent_v11010:
    CUpti_runtime_api_trace_cbid_enum = 364;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaGraphAddEventWaitNode_v11010:
    CUpti_runtime_api_trace_cbid_enum = 365;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaGraphEventWaitNodeGetEvent_v11010:
    CUpti_runtime_api_trace_cbid_enum = 366;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaGraphEventWaitNodeSetEvent_v11010:
    CUpti_runtime_api_trace_cbid_enum = 367;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaGraphExecEventRecordNodeSetEvent_v11010:
    CUpti_runtime_api_trace_cbid_enum = 368;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaGraphExecEventWaitNodeSetEvent_v11010:
    CUpti_runtime_api_trace_cbid_enum = 369;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaEventRecordWithFlags_v11010:
    CUpti_runtime_api_trace_cbid_enum = 370;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaEventRecordWithFlags_ptsz_v11010:
    CUpti_runtime_api_trace_cbid_enum = 371;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaDeviceGetDefaultMemPool_v11020:
    CUpti_runtime_api_trace_cbid_enum = 372;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaMallocAsync_v11020: CUpti_runtime_api_trace_cbid_enum = 373;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaMallocAsync_ptsz_v11020: CUpti_runtime_api_trace_cbid_enum =
    374;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaFreeAsync_v11020: CUpti_runtime_api_trace_cbid_enum = 375;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaFreeAsync_ptsz_v11020: CUpti_runtime_api_trace_cbid_enum =
    376;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaMemPoolTrimTo_v11020: CUpti_runtime_api_trace_cbid_enum =
    377;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaMemPoolSetAttribute_v11020:
    CUpti_runtime_api_trace_cbid_enum = 378;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaMemPoolGetAttribute_v11020:
    CUpti_runtime_api_trace_cbid_enum = 379;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaMemPoolSetAccess_v11020: CUpti_runtime_api_trace_cbid_enum =
    380;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaArrayGetPlane_v11020: CUpti_runtime_api_trace_cbid_enum =
    381;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaMemPoolGetAccess_v11020: CUpti_runtime_api_trace_cbid_enum =
    382;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaMemPoolCreate_v11020: CUpti_runtime_api_trace_cbid_enum =
    383;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaMemPoolDestroy_v11020: CUpti_runtime_api_trace_cbid_enum =
    384;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaDeviceSetMemPool_v11020: CUpti_runtime_api_trace_cbid_enum =
    385;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaDeviceGetMemPool_v11020: CUpti_runtime_api_trace_cbid_enum =
    386;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaMemPoolExportToShareableHandle_v11020:
    CUpti_runtime_api_trace_cbid_enum = 387;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaMemPoolImportFromShareableHandle_v11020:
    CUpti_runtime_api_trace_cbid_enum = 388;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaMemPoolExportPointer_v11020:
    CUpti_runtime_api_trace_cbid_enum = 389;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaMemPoolImportPointer_v11020:
    CUpti_runtime_api_trace_cbid_enum = 390;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaMallocFromPoolAsync_v11020:
    CUpti_runtime_api_trace_cbid_enum = 391;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaMallocFromPoolAsync_ptsz_v11020:
    CUpti_runtime_api_trace_cbid_enum = 392;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaSignalExternalSemaphoresAsync_v11020:
    CUpti_runtime_api_trace_cbid_enum = 393;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaSignalExternalSemaphoresAsync_ptsz_v11020:
    CUpti_runtime_api_trace_cbid_enum = 394;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaWaitExternalSemaphoresAsync_v11020:
    CUpti_runtime_api_trace_cbid_enum = 395;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaWaitExternalSemaphoresAsync_ptsz_v11020:
    CUpti_runtime_api_trace_cbid_enum = 396;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaGraphAddExternalSemaphoresSignalNode_v11020:
    CUpti_runtime_api_trace_cbid_enum = 397;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaGraphExternalSemaphoresSignalNodeGetParams_v11020:
    CUpti_runtime_api_trace_cbid_enum = 398;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaGraphExternalSemaphoresSignalNodeSetParams_v11020:
    CUpti_runtime_api_trace_cbid_enum = 399;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaGraphAddExternalSemaphoresWaitNode_v11020:
    CUpti_runtime_api_trace_cbid_enum = 400;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaGraphExternalSemaphoresWaitNodeGetParams_v11020:
    CUpti_runtime_api_trace_cbid_enum = 401;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaGraphExternalSemaphoresWaitNodeSetParams_v11020:
    CUpti_runtime_api_trace_cbid_enum = 402;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaGraphExecExternalSemaphoresSignalNodeSetParams_v11020:
    CUpti_runtime_api_trace_cbid_enum = 403;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaGraphExecExternalSemaphoresWaitNodeSetParams_v11020:
    CUpti_runtime_api_trace_cbid_enum = 404;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaDeviceFlushGPUDirectRDMAWrites_v11030:
    CUpti_runtime_api_trace_cbid_enum = 405;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaGetDriverEntryPoint_v11030:
    CUpti_runtime_api_trace_cbid_enum = 406;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaGetDriverEntryPoint_ptsz_v11030:
    CUpti_runtime_api_trace_cbid_enum = 407;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaGraphDebugDotPrint_v11030:
    CUpti_runtime_api_trace_cbid_enum = 408;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaStreamGetCaptureInfo_v2_v11030:
    CUpti_runtime_api_trace_cbid_enum = 409;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaStreamGetCaptureInfo_v2_ptsz_v11030:
    CUpti_runtime_api_trace_cbid_enum = 410;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaStreamUpdateCaptureDependencies_v11030:
    CUpti_runtime_api_trace_cbid_enum = 411;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaStreamUpdateCaptureDependencies_ptsz_v11030:
    CUpti_runtime_api_trace_cbid_enum = 412;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaUserObjectCreate_v11030: CUpti_runtime_api_trace_cbid_enum =
    413;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaUserObjectRetain_v11030: CUpti_runtime_api_trace_cbid_enum =
    414;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaUserObjectRelease_v11030: CUpti_runtime_api_trace_cbid_enum =
    415;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaGraphRetainUserObject_v11030:
    CUpti_runtime_api_trace_cbid_enum = 416;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaGraphReleaseUserObject_v11030:
    CUpti_runtime_api_trace_cbid_enum = 417;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaGraphInstantiateWithFlags_v11040:
    CUpti_runtime_api_trace_cbid_enum = 418;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaGraphAddMemAllocNode_v11040:
    CUpti_runtime_api_trace_cbid_enum = 419;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaGraphMemAllocNodeGetParams_v11040:
    CUpti_runtime_api_trace_cbid_enum = 420;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaGraphAddMemFreeNode_v11040:
    CUpti_runtime_api_trace_cbid_enum = 421;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaGraphMemFreeNodeGetParams_v11040:
    CUpti_runtime_api_trace_cbid_enum = 422;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaDeviceGraphMemTrim_v11040:
    CUpti_runtime_api_trace_cbid_enum = 423;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaDeviceGetGraphMemAttribute_v11040:
    CUpti_runtime_api_trace_cbid_enum = 424;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaDeviceSetGraphMemAttribute_v11040:
    CUpti_runtime_api_trace_cbid_enum = 425;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaGraphNodeSetEnabled_v11060:
    CUpti_runtime_api_trace_cbid_enum = 426;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaGraphNodeGetEnabled_v11060:
    CUpti_runtime_api_trace_cbid_enum = 427;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaArrayGetMemoryRequirements_v11060:
    CUpti_runtime_api_trace_cbid_enum = 428;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaMipmappedArrayGetMemoryRequirements_v11060:
    CUpti_runtime_api_trace_cbid_enum = 429;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaLaunchKernelExC_v11060: CUpti_runtime_api_trace_cbid_enum =
    430;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaLaunchKernelExC_ptsz_v11060:
    CUpti_runtime_api_trace_cbid_enum = 431;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaOccupancyMaxPotentialClusterSize_v11070:
    CUpti_runtime_api_trace_cbid_enum = 432;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaOccupancyMaxActiveClusters_v11070:
    CUpti_runtime_api_trace_cbid_enum = 433;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaCreateTextureObject_v2_v11080:
    CUpti_runtime_api_trace_cbid_enum = 434;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaGetTextureObjectTextureDesc_v2_v11080:
    CUpti_runtime_api_trace_cbid_enum = 435;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaGraphInstantiateWithParams_v12000:
    CUpti_runtime_api_trace_cbid_enum = 436;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaGraphInstantiateWithParams_ptsz_v12000:
    CUpti_runtime_api_trace_cbid_enum = 437;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaGraphExecGetFlags_v12000: CUpti_runtime_api_trace_cbid_enum =
    438;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaGetKernel_v12000: CUpti_runtime_api_trace_cbid_enum = 439;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaGetDeviceProperties_v12000:
    CUpti_runtime_api_trace_cbid_enum = 440;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaStreamGetId_v12000: CUpti_runtime_api_trace_cbid_enum = 441;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaStreamGetId_ptsz_v12000: CUpti_runtime_api_trace_cbid_enum =
    442;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaGraphInstantiate_v12000: CUpti_runtime_api_trace_cbid_enum =
    443;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaInitDevice_v12000: CUpti_runtime_api_trace_cbid_enum = 444;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaGraphAddNode_v12020: CUpti_runtime_api_trace_cbid_enum = 445;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaGraphNodeSetParams_v12020:
    CUpti_runtime_api_trace_cbid_enum = 446;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaGraphExecNodeSetParams_v12020:
    CUpti_runtime_api_trace_cbid_enum = 447;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaMemAdvise_v12020: CUpti_runtime_api_trace_cbid_enum = 448;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaMemPrefetchAsync_v12020: CUpti_runtime_api_trace_cbid_enum =
    449;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaMemPrefetchAsync_ptsz_v12020:
    CUpti_runtime_api_trace_cbid_enum = 450;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaFuncGetName_v12030: CUpti_runtime_api_trace_cbid_enum = 451;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaStreamBeginCaptureToGraph_v12030:
    CUpti_runtime_api_trace_cbid_enum = 452;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaStreamBeginCaptureToGraph_ptsz_v12030:
    CUpti_runtime_api_trace_cbid_enum = 453;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaGraphConditionalHandleCreate_v12030:
    CUpti_runtime_api_trace_cbid_enum = 454;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaGraphGetEdges_v12030: CUpti_runtime_api_trace_cbid_enum =
    455;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaGraphNodeGetDependencies_v12030:
    CUpti_runtime_api_trace_cbid_enum = 456;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaGraphNodeGetDependentNodes_v12030:
    CUpti_runtime_api_trace_cbid_enum = 457;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaGraphAddDependencies_v12030:
    CUpti_runtime_api_trace_cbid_enum = 458;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaGraphRemoveDependencies_v12030:
    CUpti_runtime_api_trace_cbid_enum = 459;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaGraphAddNode_v12030: CUpti_runtime_api_trace_cbid_enum = 460;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaStreamGetCaptureInfo_v12030:
    CUpti_runtime_api_trace_cbid_enum = 461;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaStreamGetCaptureInfo_ptsz_v12030:
    CUpti_runtime_api_trace_cbid_enum = 462;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaStreamUpdateCaptureDependencies_v12030:
    CUpti_runtime_api_trace_cbid_enum = 463;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaStreamUpdateCaptureDependencies_ptsz_v12030:
    CUpti_runtime_api_trace_cbid_enum = 464;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaDeviceRegisterAsyncNotification_v12040:
    CUpti_runtime_api_trace_cbid_enum = 465;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaDeviceUnregisterAsyncNotification_v12040:
    CUpti_runtime_api_trace_cbid_enum = 466;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaFuncGetParamInfo_v12040: CUpti_runtime_api_trace_cbid_enum =
    467;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaGetDriverEntryPointByVersion_v12050:
    CUpti_runtime_api_trace_cbid_enum = 468;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaGetDriverEntryPointByVersion_ptsz_v12050:
    CUpti_runtime_api_trace_cbid_enum = 469;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaLibraryLoadData_v12060: CUpti_runtime_api_trace_cbid_enum =
    470;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaLibraryLoadFromFile_v12060:
    CUpti_runtime_api_trace_cbid_enum = 471;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaLibraryUnload_v12060: CUpti_runtime_api_trace_cbid_enum =
    472;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaLibraryGetKernel_v12060: CUpti_runtime_api_trace_cbid_enum =
    473;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaLibraryGetGlobal_v12060: CUpti_runtime_api_trace_cbid_enum =
    474;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaLibraryGetManaged_v12060: CUpti_runtime_api_trace_cbid_enum =
    475;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaLibraryGetUnifiedFunction_v12060:
    CUpti_runtime_api_trace_cbid_enum = 476;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaLibraryGetKernelCount_v12060:
    CUpti_runtime_api_trace_cbid_enum = 477;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaLibraryEnumerateKernels_v12060:
    CUpti_runtime_api_trace_cbid_enum = 478;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaKernelSetAttributeForDevice_v12060:
    CUpti_runtime_api_trace_cbid_enum = 479;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaStreamGetDevice_v12080: CUpti_runtime_api_trace_cbid_enum =
    480;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaStreamGetDevice_ptsz_v12080:
    CUpti_runtime_api_trace_cbid_enum = 481;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaMemcpyBatchAsync_v12080: CUpti_runtime_api_trace_cbid_enum =
    482;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaMemcpyBatchAsync_ptsz_v12080:
    CUpti_runtime_api_trace_cbid_enum = 483;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaMemcpy3DBatchAsync_v12080:
    CUpti_runtime_api_trace_cbid_enum = 484;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaMemcpy3DBatchAsync_ptsz_v12080:
    CUpti_runtime_api_trace_cbid_enum = 485;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaEventElapsedTime_v12080: CUpti_runtime_api_trace_cbid_enum =
    486;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaMemPrefetchBatchAsync_v13000:
    CUpti_runtime_api_trace_cbid_enum = 487;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaMemPrefetchBatchAsync_ptsz_v13000:
    CUpti_runtime_api_trace_cbid_enum = 488;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaMemDiscardBatchAsync_v13000:
    CUpti_runtime_api_trace_cbid_enum = 489;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaMemDiscardBatchAsync_ptsz_v13000:
    CUpti_runtime_api_trace_cbid_enum = 490;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaMemDiscardAndPrefetchBatchAsync_v13000:
    CUpti_runtime_api_trace_cbid_enum = 491;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaMemDiscardAndPrefetchBatchAsync_ptsz_v13000:
    CUpti_runtime_api_trace_cbid_enum = 492;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaGetExportTable_v13000: CUpti_runtime_api_trace_cbid_enum =
    493;
pub const CUPTI_RUNTIME_TRACE_CBID___cudaRegisterFatBinary_v13000:
    CUpti_runtime_api_trace_cbid_enum = 494;
pub const CUPTI_RUNTIME_TRACE_CBID___cudaRegisterFatBinaryEnd_v13000:
    CUpti_runtime_api_trace_cbid_enum = 495;
pub const CUPTI_RUNTIME_TRACE_CBID___cudaUnregisterFatBinary_v13000:
    CUpti_runtime_api_trace_cbid_enum = 496;
pub const CUPTI_RUNTIME_TRACE_CBID___cudaRegisterVar_v13000: CUpti_runtime_api_trace_cbid_enum =
    497;
pub const CUPTI_RUNTIME_TRACE_CBID___cudaRegisterHostVar_v13000: CUpti_runtime_api_trace_cbid_enum =
    498;
pub const CUPTI_RUNTIME_TRACE_CBID___cudaRegisterFunction_v13000:
    CUpti_runtime_api_trace_cbid_enum = 499;
pub const CUPTI_RUNTIME_TRACE_CBID___cudaRegisterManagedVar_v13000:
    CUpti_runtime_api_trace_cbid_enum = 500;
pub const CUPTI_RUNTIME_TRACE_CBID___cudaInitModule_v13000: CUpti_runtime_api_trace_cbid_enum = 501;
pub const CUPTI_RUNTIME_TRACE_CBID___cudaPushCallConfiguration_v13000:
    CUpti_runtime_api_trace_cbid_enum = 502;
pub const CUPTI_RUNTIME_TRACE_CBID___cudaPopCallConfiguration_v13000:
    CUpti_runtime_api_trace_cbid_enum = 503;
pub const CUPTI_RUNTIME_TRACE_CBID___cudaGetKernel_v13000: CUpti_runtime_api_trace_cbid_enum = 504;
pub const CUPTI_RUNTIME_TRACE_CBID___cudaLaunchKernel_v13000: CUpti_runtime_api_trace_cbid_enum =
    505;
pub const CUPTI_RUNTIME_TRACE_CBID___cudaLaunchKernel_ptsz_v13000:
    CUpti_runtime_api_trace_cbid_enum = 506;
pub const CUPTI_RUNTIME_TRACE_CBID___cudaRegisterUnifiedTable_v13000:
    CUpti_runtime_api_trace_cbid_enum = 507;
pub const CUPTI_RUNTIME_TRACE_CBID___cudaGetProcAddress_v13000: CUpti_runtime_api_trace_cbid_enum =
    508;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaMemcpyBatchAsync_v13000: CUpti_runtime_api_trace_cbid_enum =
    509;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaMemcpyBatchAsync_ptsz_v13000:
    CUpti_runtime_api_trace_cbid_enum = 510;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaMemcpy3DBatchAsync_v13000:
    CUpti_runtime_api_trace_cbid_enum = 511;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaMemcpy3DBatchAsync_ptsz_v13000:
    CUpti_runtime_api_trace_cbid_enum = 512;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaLogsRegisterCallback_v13000:
    CUpti_runtime_api_trace_cbid_enum = 513;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaLogsUnregisterCallback_v13000:
    CUpti_runtime_api_trace_cbid_enum = 514;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaLogsCurrent_v13000: CUpti_runtime_api_trace_cbid_enum = 515;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaLogsDumpToFile_v13000: CUpti_runtime_api_trace_cbid_enum =
    516;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaLogsDumpToMemory_v13000: CUpti_runtime_api_trace_cbid_enum =
    517;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaMemGetDefaultMemPool_v13000:
    CUpti_runtime_api_trace_cbid_enum = 518;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaMemGetMemPool_v13000: CUpti_runtime_api_trace_cbid_enum =
    519;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaMemSetMemPool_v13000: CUpti_runtime_api_trace_cbid_enum =
    520;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaDeviceGetHostAtomicCapabilities_v13000:
    CUpti_runtime_api_trace_cbid_enum = 521;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaDeviceGetP2PAtomicCapabilities_v13000:
    CUpti_runtime_api_trace_cbid_enum = 522;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaDeviceGetDevResource_v13010:
    CUpti_runtime_api_trace_cbid_enum = 523;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaDevSmResourceSplitByCount_v13010:
    CUpti_runtime_api_trace_cbid_enum = 524;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaDevResourceGenerateDesc_v13010:
    CUpti_runtime_api_trace_cbid_enum = 525;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaGreenCtxCreate_v13010: CUpti_runtime_api_trace_cbid_enum =
    526;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaExecutionCtxDestroy_v13010:
    CUpti_runtime_api_trace_cbid_enum = 527;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaExecutionCtxGetDevResource_v13010:
    CUpti_runtime_api_trace_cbid_enum = 528;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaExecutionCtxGetDevice_v13010:
    CUpti_runtime_api_trace_cbid_enum = 529;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaExecutionCtxGetId_v13010: CUpti_runtime_api_trace_cbid_enum =
    530;
pub const CUPTI_RUNTIME_TRACE_CBID_cuda531: CUpti_runtime_api_trace_cbid_enum = 531;
pub const CUPTI_RUNTIME_TRACE_CBID_cuda532: CUpti_runtime_api_trace_cbid_enum = 532;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaExecutionCtxStreamCreate_v13010:
    CUpti_runtime_api_trace_cbid_enum = 533;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaExecutionCtxSynchronize_v13010:
    CUpti_runtime_api_trace_cbid_enum = 534;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaGraphConditionalHandleCreate_v2_v13010:
    CUpti_runtime_api_trace_cbid_enum = 535;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaStreamGetDevResource_v13010:
    CUpti_runtime_api_trace_cbid_enum = 536;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaStreamGetDevResource_ptsz_v13010:
    CUpti_runtime_api_trace_cbid_enum = 537;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaGraphNodeGetContainingGraph_v13010:
    CUpti_runtime_api_trace_cbid_enum = 538;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaGraphNodeGetLocalId_v13010:
    CUpti_runtime_api_trace_cbid_enum = 539;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaGraphNodeGetToolsId_v13010:
    CUpti_runtime_api_trace_cbid_enum = 540;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaGraphGetId_v13010: CUpti_runtime_api_trace_cbid_enum = 541;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaGraphExecGetId_v13010: CUpti_runtime_api_trace_cbid_enum =
    542;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaExecutionCtxRecordEvent_v13010:
    CUpti_runtime_api_trace_cbid_enum = 543;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaExecutionCtxWaitEvent_v13010:
    CUpti_runtime_api_trace_cbid_enum = 544;
pub const CUPTI_RUNTIME_TRACE_CBID_cuda545: CUpti_runtime_api_trace_cbid_enum = 545;
pub const CUPTI_RUNTIME_TRACE_CBID_cuda546: CUpti_runtime_api_trace_cbid_enum = 546;
pub const CUPTI_RUNTIME_TRACE_CBID_cuda547: CUpti_runtime_api_trace_cbid_enum = 547;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaDeviceGetExecutionCtx_v13010:
    CUpti_runtime_api_trace_cbid_enum = 548;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaDevSmResourceSplit_v13010:
    CUpti_runtime_api_trace_cbid_enum = 549;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaLaunchHostFunc_v2_v13020: CUpti_runtime_api_trace_cbid_enum =
    550;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaLaunchHostFunc_v2_ptsz_v13020:
    CUpti_runtime_api_trace_cbid_enum = 551;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaFuncGetParamCount_v13020: CUpti_runtime_api_trace_cbid_enum =
    552;
pub const CUPTI_RUNTIME_TRACE_CBID_cuda553: CUpti_runtime_api_trace_cbid_enum = 553;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaMemcpyWithAttributesAsync_v13020:
    CUpti_runtime_api_trace_cbid_enum = 554;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaMemcpyWithAttributesAsync_ptsz_v13020:
    CUpti_runtime_api_trace_cbid_enum = 555;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaMemcpy3DWithAttributesAsync_v13020:
    CUpti_runtime_api_trace_cbid_enum = 556;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaMemcpy3DWithAttributesAsync_ptsz_v13020:
    CUpti_runtime_api_trace_cbid_enum = 557;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaGraphNodeGetParams_v13020:
    CUpti_runtime_api_trace_cbid_enum = 558;
pub const CUPTI_RUNTIME_TRACE_CBID_cuda559: CUpti_runtime_api_trace_cbid_enum = 559;
pub const CUPTI_RUNTIME_TRACE_CBID_cuda560: CUpti_runtime_api_trace_cbid_enum = 560;
pub const CUPTI_RUNTIME_TRACE_CBID_cuda561: CUpti_runtime_api_trace_cbid_enum = 561;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaStreamBeginRecaptureToGraph_v13030:
    CUpti_runtime_api_trace_cbid_enum = 562;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaStreamBeginRecaptureToGraph_ptsz_v13030:
    CUpti_runtime_api_trace_cbid_enum = 563;
pub const CUPTI_RUNTIME_TRACE_CBID_cuda564: CUpti_runtime_api_trace_cbid_enum = 564;
pub const CUPTI_RUNTIME_TRACE_CBID_cudaMemGetLocationInfo_v13040:
    CUpti_runtime_api_trace_cbid_enum = 565;
pub const CUPTI_RUNTIME_TRACE_CBID_SIZE: CUpti_runtime_api_trace_cbid_enum = 566;
pub const CUPTI_RUNTIME_TRACE_CBID_FORCE_INT: CUpti_runtime_api_trace_cbid_enum = 2147483647;
pub type CUpti_runtime_api_trace_cbid_enum = ::std::os::raw::c_int;
pub use self::CUpti_runtime_api_trace_cbid_enum as CUpti_runtime_api_trace_cbid;
pub const CUPTI_CBID_NVTX_INVALID: CUpti_nvtx_api_trace_cbid = 0;
pub const CUPTI_CBID_NVTX_nvtxMarkA: CUpti_nvtx_api_trace_cbid = 1;
pub const CUPTI_CBID_NVTX_nvtxMarkW: CUpti_nvtx_api_trace_cbid = 2;
pub const CUPTI_CBID_NVTX_nvtxMarkEx: CUpti_nvtx_api_trace_cbid = 3;
pub const CUPTI_CBID_NVTX_nvtxRangeStartA: CUpti_nvtx_api_trace_cbid = 4;
pub const CUPTI_CBID_NVTX_nvtxRangeStartW: CUpti_nvtx_api_trace_cbid = 5;
pub const CUPTI_CBID_NVTX_nvtxRangeStartEx: CUpti_nvtx_api_trace_cbid = 6;
pub const CUPTI_CBID_NVTX_nvtxRangeEnd: CUpti_nvtx_api_trace_cbid = 7;
pub const CUPTI_CBID_NVTX_nvtxRangePushA: CUpti_nvtx_api_trace_cbid = 8;
pub const CUPTI_CBID_NVTX_nvtxRangePushW: CUpti_nvtx_api_trace_cbid = 9;
pub const CUPTI_CBID_NVTX_nvtxRangePushEx: CUpti_nvtx_api_trace_cbid = 10;
pub const CUPTI_CBID_NVTX_nvtxRangePop: CUpti_nvtx_api_trace_cbid = 11;
pub const CUPTI_CBID_NVTX_nvtxNameCategoryA: CUpti_nvtx_api_trace_cbid = 12;
pub const CUPTI_CBID_NVTX_nvtxNameCategoryW: CUpti_nvtx_api_trace_cbid = 13;
pub const CUPTI_CBID_NVTX_nvtxNameOsThreadA: CUpti_nvtx_api_trace_cbid = 14;
pub const CUPTI_CBID_NVTX_nvtxNameOsThreadW: CUpti_nvtx_api_trace_cbid = 15;
pub const CUPTI_CBID_NVTX_nvtxNameCuDeviceA: CUpti_nvtx_api_trace_cbid = 16;
pub const CUPTI_CBID_NVTX_nvtxNameCuDeviceW: CUpti_nvtx_api_trace_cbid = 17;
pub const CUPTI_CBID_NVTX_nvtxNameCuContextA: CUpti_nvtx_api_trace_cbid = 18;
pub const CUPTI_CBID_NVTX_nvtxNameCuContextW: CUpti_nvtx_api_trace_cbid = 19;
pub const CUPTI_CBID_NVTX_nvtxNameCuStreamA: CUpti_nvtx_api_trace_cbid = 20;
pub const CUPTI_CBID_NVTX_nvtxNameCuStreamW: CUpti_nvtx_api_trace_cbid = 21;
pub const CUPTI_CBID_NVTX_nvtxNameCuEventA: CUpti_nvtx_api_trace_cbid = 22;
pub const CUPTI_CBID_NVTX_nvtxNameCuEventW: CUpti_nvtx_api_trace_cbid = 23;
pub const CUPTI_CBID_NVTX_nvtxNameCudaDeviceA: CUpti_nvtx_api_trace_cbid = 24;
pub const CUPTI_CBID_NVTX_nvtxNameCudaDeviceW: CUpti_nvtx_api_trace_cbid = 25;
pub const CUPTI_CBID_NVTX_nvtxNameCudaStreamA: CUpti_nvtx_api_trace_cbid = 26;
pub const CUPTI_CBID_NVTX_nvtxNameCudaStreamW: CUpti_nvtx_api_trace_cbid = 27;
pub const CUPTI_CBID_NVTX_nvtxNameCudaEventA: CUpti_nvtx_api_trace_cbid = 28;
pub const CUPTI_CBID_NVTX_nvtxNameCudaEventW: CUpti_nvtx_api_trace_cbid = 29;
pub const CUPTI_CBID_NVTX_nvtxDomainMarkEx: CUpti_nvtx_api_trace_cbid = 30;
pub const CUPTI_CBID_NVTX_nvtxDomainRangeStartEx: CUpti_nvtx_api_trace_cbid = 31;
pub const CUPTI_CBID_NVTX_nvtxDomainRangeEnd: CUpti_nvtx_api_trace_cbid = 32;
pub const CUPTI_CBID_NVTX_nvtxDomainRangePushEx: CUpti_nvtx_api_trace_cbid = 33;
pub const CUPTI_CBID_NVTX_nvtxDomainRangePop: CUpti_nvtx_api_trace_cbid = 34;
pub const CUPTI_CBID_NVTX_nvtxDomainResourceCreate: CUpti_nvtx_api_trace_cbid = 35;
pub const CUPTI_CBID_NVTX_nvtxDomainResourceDestroy: CUpti_nvtx_api_trace_cbid = 36;
pub const CUPTI_CBID_NVTX_nvtxDomainNameCategoryA: CUpti_nvtx_api_trace_cbid = 37;
pub const CUPTI_CBID_NVTX_nvtxDomainNameCategoryW: CUpti_nvtx_api_trace_cbid = 38;
pub const CUPTI_CBID_NVTX_nvtxDomainRegisterStringA: CUpti_nvtx_api_trace_cbid = 39;
pub const CUPTI_CBID_NVTX_nvtxDomainRegisterStringW: CUpti_nvtx_api_trace_cbid = 40;
pub const CUPTI_CBID_NVTX_nvtxDomainCreateA: CUpti_nvtx_api_trace_cbid = 41;
pub const CUPTI_CBID_NVTX_nvtxDomainCreateW: CUpti_nvtx_api_trace_cbid = 42;
pub const CUPTI_CBID_NVTX_nvtxDomainDestroy: CUpti_nvtx_api_trace_cbid = 43;
pub const CUPTI_CBID_NVTX_nvtxDomainSyncUserCreate: CUpti_nvtx_api_trace_cbid = 44;
pub const CUPTI_CBID_NVTX_nvtxDomainSyncUserDestroy: CUpti_nvtx_api_trace_cbid = 45;
pub const CUPTI_CBID_NVTX_nvtxDomainSyncUserAcquireStart: CUpti_nvtx_api_trace_cbid = 46;
pub const CUPTI_CBID_NVTX_nvtxDomainSyncUserAcquireFailed: CUpti_nvtx_api_trace_cbid = 47;
pub const CUPTI_CBID_NVTX_nvtxDomainSyncUserAcquireSuccess: CUpti_nvtx_api_trace_cbid = 48;
pub const CUPTI_CBID_NVTX_nvtxDomainSyncUserReleasing: CUpti_nvtx_api_trace_cbid = 49;
pub const CUPTI_CBID_NVTX_SIZE: CUpti_nvtx_api_trace_cbid = 50;
pub const CUPTI_CBID_NVTX_FORCE_INT: CUpti_nvtx_api_trace_cbid = 2147483647;
pub type CUpti_nvtx_api_trace_cbid = ::std::os::raw::c_int;
pub const CUPTI_PC_SAMPLING_COLLECTION_MODE_INVALID: CUpti_PCSamplingCollectionMode = 0;
pub const CUPTI_PC_SAMPLING_COLLECTION_MODE_CONTINUOUS: CUpti_PCSamplingCollectionMode = 1;
pub const CUPTI_PC_SAMPLING_COLLECTION_MODE_KERNEL_SERIALIZED: CUpti_PCSamplingCollectionMode = 2;
pub type CUpti_PCSamplingCollectionMode = ::std::os::raw::c_int;
#[repr(C)]
#[repr(align(8))]
#[derive(Debug, Default, Copy, Clone)]
pub struct CUpti_PCSamplingStallReason {
    pub pcSamplingStallReasonIndex: u32,
    pub samples: u32,
}
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_PCSamplingPCData {
    pub size: usize,
    pub cubinCrc: u64,
    pub pcOffset: u64,
    pub functionIndex: u32,
    pub pad: u32,
    pub functionName: *mut ::std::os::raw::c_char,
    pub stallReasonCount: usize,
    pub stallReason: *mut CUpti_PCSamplingStallReason,
    pub correlationId: u32,
}
impl Default for CUpti_PCSamplingPCData {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
pub const CUPTI_PC_SAMPLING_OUTPUT_DATA_FORMAT_INVALID: CUpti_PCSamplingOutputDataFormat = 0;
pub const CUPTI_PC_SAMPLING_OUTPUT_DATA_FORMAT_PARSED: CUpti_PCSamplingOutputDataFormat = 1;
pub type CUpti_PCSamplingOutputDataFormat = ::std::os::raw::c_int;
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_PCSamplingData {
    pub size: usize,
    pub collectNumPcs: usize,
    pub totalSamples: u64,
    pub droppedSamples: u64,
    pub totalNumPcs: usize,
    pub remainingNumPcs: usize,
    pub rangeId: u64,
    pub pPcData: *mut CUpti_PCSamplingPCData,
    pub nonUsrKernelsTotalSamples: u64,
    pub hardwareBufferFull: u8,
}
impl Default for CUpti_PCSamplingData {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
pub const CUPTI_PC_SAMPLING_CONFIGURATION_ATTR_TYPE_INVALID:
    CUpti_PCSamplingConfigurationAttributeType = 0;
pub const CUPTI_PC_SAMPLING_CONFIGURATION_ATTR_TYPE_SAMPLING_PERIOD:
    CUpti_PCSamplingConfigurationAttributeType = 1;
pub const CUPTI_PC_SAMPLING_CONFIGURATION_ATTR_TYPE_STALL_REASON:
    CUpti_PCSamplingConfigurationAttributeType = 2;
pub const CUPTI_PC_SAMPLING_CONFIGURATION_ATTR_TYPE_SCRATCH_BUFFER_SIZE:
    CUpti_PCSamplingConfigurationAttributeType = 3;
pub const CUPTI_PC_SAMPLING_CONFIGURATION_ATTR_TYPE_HARDWARE_BUFFER_SIZE:
    CUpti_PCSamplingConfigurationAttributeType = 4;
pub const CUPTI_PC_SAMPLING_CONFIGURATION_ATTR_TYPE_COLLECTION_MODE:
    CUpti_PCSamplingConfigurationAttributeType = 5;
pub const CUPTI_PC_SAMPLING_CONFIGURATION_ATTR_TYPE_ENABLE_START_STOP_CONTROL:
    CUpti_PCSamplingConfigurationAttributeType = 6;
pub const CUPTI_PC_SAMPLING_CONFIGURATION_ATTR_TYPE_OUTPUT_DATA_FORMAT:
    CUpti_PCSamplingConfigurationAttributeType = 7;
pub const CUPTI_PC_SAMPLING_CONFIGURATION_ATTR_TYPE_SAMPLING_DATA_BUFFER:
    CUpti_PCSamplingConfigurationAttributeType = 8;
pub const CUPTI_PC_SAMPLING_CONFIGURATION_ATTR_TYPE_WORKER_THREAD_PERIODIC_SLEEP_SPAN:
    CUpti_PCSamplingConfigurationAttributeType = 9;
pub const CUPTI_PC_SAMPLING_CONFIGURATION_ATTR_TYPE_FORCE_INT:
    CUpti_PCSamplingConfigurationAttributeType = 2147483647;
pub type CUpti_PCSamplingConfigurationAttributeType = ::std::os::raw::c_int;
#[repr(C)]
#[derive(Copy, Clone)]
pub struct CUpti_PCSamplingConfigurationInfo {
    pub attributeType: CUpti_PCSamplingConfigurationAttributeType,
    pub attributeStatus: CUptiResult,
    pub attributeData: CUpti_PCSamplingConfigurationInfo__bindgen_ty_1,
}
#[repr(C)]
#[derive(Copy, Clone)]
pub union CUpti_PCSamplingConfigurationInfo__bindgen_ty_1 {
    pub invalidData: CUpti_PCSamplingConfigurationInfo__bindgen_ty_1__bindgen_ty_1,
    pub samplingPeriodData: CUpti_PCSamplingConfigurationInfo__bindgen_ty_1__bindgen_ty_2,
    pub stallReasonData: CUpti_PCSamplingConfigurationInfo__bindgen_ty_1__bindgen_ty_3,
    pub scratchBufferSizeData: CUpti_PCSamplingConfigurationInfo__bindgen_ty_1__bindgen_ty_4,
    pub hardwareBufferSizeData: CUpti_PCSamplingConfigurationInfo__bindgen_ty_1__bindgen_ty_5,
    pub collectionModeData: CUpti_PCSamplingConfigurationInfo__bindgen_ty_1__bindgen_ty_6,
    pub enableStartStopControlData: CUpti_PCSamplingConfigurationInfo__bindgen_ty_1__bindgen_ty_7,
    pub outputDataFormatData: CUpti_PCSamplingConfigurationInfo__bindgen_ty_1__bindgen_ty_8,
    pub samplingDataBufferData: CUpti_PCSamplingConfigurationInfo__bindgen_ty_1__bindgen_ty_9,
    pub workerThreadPeriodicSleepSpanData:
        CUpti_PCSamplingConfigurationInfo__bindgen_ty_1__bindgen_ty_10,
}
#[repr(C)]
#[derive(Debug, Default, Copy, Clone)]
pub struct CUpti_PCSamplingConfigurationInfo__bindgen_ty_1__bindgen_ty_1 {
    pub data: [u64; 3usize],
}
#[repr(C)]
#[derive(Debug, Default, Copy, Clone)]
pub struct CUpti_PCSamplingConfigurationInfo__bindgen_ty_1__bindgen_ty_2 {
    pub samplingPeriod: u32,
}
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_PCSamplingConfigurationInfo__bindgen_ty_1__bindgen_ty_3 {
    pub stallReasonCount: usize,
    pub pStallReasonIndex: *mut u32,
}
impl Default for CUpti_PCSamplingConfigurationInfo__bindgen_ty_1__bindgen_ty_3 {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
#[repr(C)]
#[derive(Debug, Default, Copy, Clone)]
pub struct CUpti_PCSamplingConfigurationInfo__bindgen_ty_1__bindgen_ty_4 {
    pub scratchBufferSize: usize,
}
#[repr(C)]
#[derive(Debug, Default, Copy, Clone)]
pub struct CUpti_PCSamplingConfigurationInfo__bindgen_ty_1__bindgen_ty_5 {
    pub hardwareBufferSize: usize,
}
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_PCSamplingConfigurationInfo__bindgen_ty_1__bindgen_ty_6 {
    pub collectionMode: CUpti_PCSamplingCollectionMode,
}
impl Default for CUpti_PCSamplingConfigurationInfo__bindgen_ty_1__bindgen_ty_6 {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
#[repr(C)]
#[derive(Debug, Default, Copy, Clone)]
pub struct CUpti_PCSamplingConfigurationInfo__bindgen_ty_1__bindgen_ty_7 {
    pub enableStartStopControl: u32,
}
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_PCSamplingConfigurationInfo__bindgen_ty_1__bindgen_ty_8 {
    pub outputDataFormat: CUpti_PCSamplingOutputDataFormat,
}
impl Default for CUpti_PCSamplingConfigurationInfo__bindgen_ty_1__bindgen_ty_8 {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_PCSamplingConfigurationInfo__bindgen_ty_1__bindgen_ty_9 {
    pub samplingDataBuffer: *mut ::std::os::raw::c_void,
}
impl Default for CUpti_PCSamplingConfigurationInfo__bindgen_ty_1__bindgen_ty_9 {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
#[repr(C)]
#[derive(Debug, Default, Copy, Clone)]
pub struct CUpti_PCSamplingConfigurationInfo__bindgen_ty_1__bindgen_ty_10 {
    pub workerThreadPeriodicSleepSpan: u32,
}
impl Default for CUpti_PCSamplingConfigurationInfo__bindgen_ty_1 {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
impl Default for CUpti_PCSamplingConfigurationInfo {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_PCSamplingConfigurationInfoParams {
    pub size: usize,
    pub pPriv: *mut ::std::os::raw::c_void,
    pub ctx: CUcontext,
    pub numAttributes: usize,
    pub pPCSamplingConfigurationInfo: *mut CUpti_PCSamplingConfigurationInfo,
}
impl Default for CUpti_PCSamplingConfigurationInfoParams {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_PCSamplingGetDataParams {
    pub size: usize,
    pub pPriv: *mut ::std::os::raw::c_void,
    pub ctx: CUcontext,
    pub pcSamplingData: *mut ::std::os::raw::c_void,
}
impl Default for CUpti_PCSamplingGetDataParams {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_PCSamplingEnableParams {
    pub size: usize,
    pub pPriv: *mut ::std::os::raw::c_void,
    pub ctx: CUcontext,
}
impl Default for CUpti_PCSamplingEnableParams {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_PCSamplingDisableParams {
    pub size: usize,
    pub pPriv: *mut ::std::os::raw::c_void,
    pub ctx: CUcontext,
}
impl Default for CUpti_PCSamplingDisableParams {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_PCSamplingStartParams {
    pub size: usize,
    pub pPriv: *mut ::std::os::raw::c_void,
    pub ctx: CUcontext,
}
impl Default for CUpti_PCSamplingStartParams {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_PCSamplingStopParams {
    pub size: usize,
    pub pPriv: *mut ::std::os::raw::c_void,
    pub ctx: CUcontext,
}
impl Default for CUpti_PCSamplingStopParams {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_PCSamplingGetNumStallReasonsParams {
    pub size: usize,
    pub pPriv: *mut ::std::os::raw::c_void,
    pub ctx: CUcontext,
    pub numStallReasons: *mut usize,
}
impl Default for CUpti_PCSamplingGetNumStallReasonsParams {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_PCSamplingGetStallReasonsParams {
    pub size: usize,
    pub pPriv: *mut ::std::os::raw::c_void,
    pub ctx: CUcontext,
    pub numStallReasons: usize,
    pub stallReasonIndex: *mut u32,
    pub stallReasons: *mut *mut ::std::os::raw::c_char,
}
impl Default for CUpti_PCSamplingGetStallReasonsParams {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_GetSassToSourceCorrelationParams {
    pub size: usize,
    pub cubin: *const ::std::os::raw::c_void,
    pub functionName: *const ::std::os::raw::c_char,
    pub cubinSize: usize,
    pub lineNumber: u32,
    pub pcOffset: u64,
    pub fileName: *mut ::std::os::raw::c_char,
    pub dirName: *mut ::std::os::raw::c_char,
}
impl Default for CUpti_GetSassToSourceCorrelationParams {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_GetCubinCrcParams {
    pub size: usize,
    pub cubinSize: usize,
    pub cubin: *const ::std::os::raw::c_void,
    pub cubinCrc: u64,
}
impl Default for CUpti_GetCubinCrcParams {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
pub type CUpti_ComputeCrcCallbackFunc = ::std::option::Option<
    unsafe extern "C" fn(
        cubin: *const ::std::os::raw::c_void,
        cubinSize: usize,
        cubinCrc: *mut u64,
    ),
>;
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_PmSampling_Object {
    _unused: [u8; 0],
}
pub const CUPTI_PM_SAMPLING_TRIGGER_MODE_GPU_SYSCLK_INTERVAL: CUpti_PmSampling_TriggerMode = 0;
pub const CUPTI_PM_SAMPLING_TRIGGER_MODE_GPU_TIME_INTERVAL: CUpti_PmSampling_TriggerMode = 1;
pub const CUPTI_PM_SAMPLING_TRIGGER_MODE_COUNT: CUpti_PmSampling_TriggerMode = 2;
pub type CUpti_PmSampling_TriggerMode = ::std::os::raw::c_int;
pub const CUPTI_PM_SAMPLING_DECODE_STOP_REASON_OTHER: CUpti_PmSampling_DecodeStopReason = 0;
pub const CUPTI_PM_SAMPLING_DECODE_STOP_REASON_COUNTER_DATA_FULL:
    CUpti_PmSampling_DecodeStopReason = 1;
pub const CUPTI_PM_SAMPLING_DECODE_STOP_REASON_END_OF_RECORDS: CUpti_PmSampling_DecodeStopReason =
    2;
pub const CUPTI_PM_SAMPLING_DECODE_STOP_REASON_COUNT: CUpti_PmSampling_DecodeStopReason = 3;
pub type CUpti_PmSampling_DecodeStopReason = ::std::os::raw::c_int;
pub const CUPTI_PM_SAMPLING_HARDWARE_BUFFER_APPEND_MODE_KEEP_OLDEST:
    CUpti_PmSampling_HardwareBuffer_AppendMode = 0;
pub const CUPTI_PM_SAMPLING_HARDWARE_BUFFER_APPEND_MODE_KEEP_LATEST:
    CUpti_PmSampling_HardwareBuffer_AppendMode = 1;
pub type CUpti_PmSampling_HardwareBuffer_AppendMode = ::std::os::raw::c_int;
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_PmSampling_SetConfig_Params {
    pub structSize: usize,
    pub pPriv: *mut ::std::os::raw::c_void,
    pub pPmSamplingObject: *mut CUpti_PmSampling_Object,
    pub configSize: usize,
    pub pConfig: *const u8,
    pub hardwareBufferSize: usize,
    pub samplingInterval: u64,
    pub triggerMode: CUpti_PmSampling_TriggerMode,
    pub hwBufferAppendMode: CUpti_PmSampling_HardwareBuffer_AppendMode,
}
impl Default for CUpti_PmSampling_SetConfig_Params {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_PmSampling_Enable_Params {
    pub structSize: usize,
    pub pPriv: *mut ::std::os::raw::c_void,
    pub deviceIndex: usize,
    pub pPmSamplingObject: *mut CUpti_PmSampling_Object,
}
impl Default for CUpti_PmSampling_Enable_Params {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_PmSampling_Disable_Params {
    pub structSize: usize,
    pub pPriv: *mut ::std::os::raw::c_void,
    pub pPmSamplingObject: *mut CUpti_PmSampling_Object,
}
impl Default for CUpti_PmSampling_Disable_Params {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_PmSampling_Start_Params {
    pub structSize: usize,
    pub pPriv: *mut ::std::os::raw::c_void,
    pub pPmSamplingObject: *mut CUpti_PmSampling_Object,
}
impl Default for CUpti_PmSampling_Start_Params {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_PmSampling_Stop_Params {
    pub structSize: usize,
    pub pPriv: *mut ::std::os::raw::c_void,
    pub pPmSamplingObject: *mut CUpti_PmSampling_Object,
}
impl Default for CUpti_PmSampling_Stop_Params {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_PmSampling_DecodeData_Params {
    pub structSize: usize,
    pub pPriv: *mut ::std::os::raw::c_void,
    pub pPmSamplingObject: *mut CUpti_PmSampling_Object,
    pub pCounterDataImage: *mut u8,
    pub counterDataImageSize: usize,
    pub decodeStopReason: CUpti_PmSampling_DecodeStopReason,
    pub overflow: u8,
}
impl Default for CUpti_PmSampling_DecodeData_Params {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_PmSampling_GetCounterAvailability_Params {
    pub structSize: usize,
    pub pPriv: *mut ::std::os::raw::c_void,
    pub deviceIndex: usize,
    pub counterAvailabilityImageSize: usize,
    pub pCounterAvailabilityImage: *mut u8,
}
impl Default for CUpti_PmSampling_GetCounterAvailability_Params {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_PmSampling_GetCounterDataSize_Params {
    pub structSize: usize,
    pub pPriv: *mut ::std::os::raw::c_void,
    pub pPmSamplingObject: *mut CUpti_PmSampling_Object,
    pub pMetricNames: *mut *const ::std::os::raw::c_char,
    pub numMetrics: usize,
    pub maxSamples: u32,
    pub counterDataSize: usize,
}
impl Default for CUpti_PmSampling_GetCounterDataSize_Params {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_PmSampling_CounterDataImage_Initialize_Params {
    pub structSize: usize,
    pub pPriv: *mut ::std::os::raw::c_void,
    pub pPmSamplingObject: *mut CUpti_PmSampling_Object,
    pub counterDataSize: usize,
    pub pCounterData: *mut u8,
}
impl Default for CUpti_PmSampling_CounterDataImage_Initialize_Params {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_PmSampling_GetCounterDataInfo_Params {
    pub structSize: usize,
    pub pPriv: *mut ::std::os::raw::c_void,
    pub pCounterDataImage: *const u8,
    pub counterDataImageSize: usize,
    pub numTotalSamples: usize,
    pub numPopulatedSamples: usize,
    pub numCompletedSamples: usize,
}
impl Default for CUpti_PmSampling_GetCounterDataInfo_Params {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_PmSampling_CounterData_GetSampleInfo_Params {
    pub structSize: usize,
    pub pPriv: *mut ::std::os::raw::c_void,
    pub pPmSamplingObject: *mut CUpti_PmSampling_Object,
    pub pCounterDataImage: *const u8,
    pub counterDataImageSize: usize,
    pub sampleIndex: usize,
    pub startTimestamp: u64,
    pub endTimestamp: u64,
}
impl Default for CUpti_PmSampling_CounterData_GetSampleInfo_Params {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
pub const CUPTI_Range_INVALID: CUpti_ProfilerRange = 0;
pub const CUPTI_AutoRange: CUpti_ProfilerRange = 1;
pub const CUPTI_UserRange: CUpti_ProfilerRange = 2;
pub const CUPTI_Range_COUNT: CUpti_ProfilerRange = 3;
pub type CUpti_ProfilerRange = ::std::os::raw::c_int;
pub const CUPTI_Replay_INVALID: CUpti_ProfilerReplayMode = 0;
pub const CUPTI_ApplicationReplay: CUpti_ProfilerReplayMode = 1;
pub const CUPTI_KernelReplay: CUpti_ProfilerReplayMode = 2;
pub const CUPTI_UserReplay: CUpti_ProfilerReplayMode = 3;
pub const CUPTI_Replay_COUNT: CUpti_ProfilerReplayMode = 4;
pub type CUpti_ProfilerReplayMode = ::std::os::raw::c_int;
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_Profiler_Initialize_Params {
    pub structSize: usize,
    pub pPriv: *mut ::std::os::raw::c_void,
}
impl Default for CUpti_Profiler_Initialize_Params {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_Profiler_DeInitialize_Params {
    pub structSize: usize,
    pub pPriv: *mut ::std::os::raw::c_void,
}
impl Default for CUpti_Profiler_DeInitialize_Params {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_Profiler_CounterDataImageOptions {
    pub structSize: usize,
    pub pPriv: *mut ::std::os::raw::c_void,
    pub pCounterDataPrefix: *const u8,
    pub counterDataPrefixSize: usize,
    pub maxNumRanges: u32,
    pub maxNumRangeTreeNodes: u32,
    pub maxRangeNameLength: u32,
}
impl Default for CUpti_Profiler_CounterDataImageOptions {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_Profiler_CounterDataImage_CalculateSize_Params {
    pub structSize: usize,
    pub pPriv: *mut ::std::os::raw::c_void,
    pub sizeofCounterDataImageOptions: usize,
    pub pOptions: *const CUpti_Profiler_CounterDataImageOptions,
    pub counterDataImageSize: usize,
}
impl Default for CUpti_Profiler_CounterDataImage_CalculateSize_Params {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_Profiler_CounterDataImage_Initialize_Params {
    pub structSize: usize,
    pub pPriv: *mut ::std::os::raw::c_void,
    pub sizeofCounterDataImageOptions: usize,
    pub pOptions: *const CUpti_Profiler_CounterDataImageOptions,
    pub counterDataImageSize: usize,
    pub pCounterDataImage: *mut u8,
}
impl Default for CUpti_Profiler_CounterDataImage_Initialize_Params {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_Profiler_CounterDataImage_CalculateScratchBufferSize_Params {
    pub structSize: usize,
    pub pPriv: *mut ::std::os::raw::c_void,
    pub counterDataImageSize: usize,
    pub pCounterDataImage: *mut u8,
    pub counterDataScratchBufferSize: usize,
}
impl Default for CUpti_Profiler_CounterDataImage_CalculateScratchBufferSize_Params {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_Profiler_CounterDataImage_InitializeScratchBuffer_Params {
    pub structSize: usize,
    pub pPriv: *mut ::std::os::raw::c_void,
    pub counterDataImageSize: usize,
    pub pCounterDataImage: *mut u8,
    pub counterDataScratchBufferSize: usize,
    pub pCounterDataScratchBuffer: *mut u8,
}
impl Default for CUpti_Profiler_CounterDataImage_InitializeScratchBuffer_Params {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_Profiler_BeginSession_Params {
    pub structSize: usize,
    pub pPriv: *mut ::std::os::raw::c_void,
    pub ctx: CUcontext,
    pub counterDataImageSize: usize,
    pub pCounterDataImage: *mut u8,
    pub counterDataScratchBufferSize: usize,
    pub pCounterDataScratchBuffer: *mut u8,
    pub bDumpCounterDataInFile: u8,
    pub pCounterDataFilePath: *const ::std::os::raw::c_char,
    pub range: CUpti_ProfilerRange,
    pub replayMode: CUpti_ProfilerReplayMode,
    pub maxRangesPerPass: usize,
    pub maxLaunchesPerPass: usize,
}
impl Default for CUpti_Profiler_BeginSession_Params {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_Profiler_EndSession_Params {
    pub structSize: usize,
    pub pPriv: *mut ::std::os::raw::c_void,
    pub ctx: CUcontext,
}
impl Default for CUpti_Profiler_EndSession_Params {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_Profiler_SetConfig_Params {
    pub structSize: usize,
    pub pPriv: *mut ::std::os::raw::c_void,
    pub ctx: CUcontext,
    pub pConfig: *const u8,
    pub configSize: usize,
    pub minNestingLevel: u16,
    pub numNestingLevels: u16,
    pub passIndex: usize,
    pub targetNestingLevel: u16,
}
impl Default for CUpti_Profiler_SetConfig_Params {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_Profiler_UnsetConfig_Params {
    pub structSize: usize,
    pub pPriv: *mut ::std::os::raw::c_void,
    pub ctx: CUcontext,
}
impl Default for CUpti_Profiler_UnsetConfig_Params {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_Profiler_BeginPass_Params {
    pub structSize: usize,
    pub pPriv: *mut ::std::os::raw::c_void,
    pub ctx: CUcontext,
}
impl Default for CUpti_Profiler_BeginPass_Params {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_Profiler_EndPass_Params {
    pub structSize: usize,
    pub pPriv: *mut ::std::os::raw::c_void,
    pub ctx: CUcontext,
    pub targetNestingLevel: u16,
    pub passIndex: usize,
    pub allPassesSubmitted: u8,
}
impl Default for CUpti_Profiler_EndPass_Params {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_Profiler_EnableProfiling_Params {
    pub structSize: usize,
    pub pPriv: *mut ::std::os::raw::c_void,
    pub ctx: CUcontext,
}
impl Default for CUpti_Profiler_EnableProfiling_Params {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_Profiler_DisableProfiling_Params {
    pub structSize: usize,
    pub pPriv: *mut ::std::os::raw::c_void,
    pub ctx: CUcontext,
}
impl Default for CUpti_Profiler_DisableProfiling_Params {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_Profiler_IsPassCollected_Params {
    pub structSize: usize,
    pub pPriv: *mut ::std::os::raw::c_void,
    pub ctx: CUcontext,
    pub numRangesDropped: usize,
    pub numTraceBytesDropped: usize,
    pub onePassCollected: u8,
    pub allPassesCollected: u8,
}
impl Default for CUpti_Profiler_IsPassCollected_Params {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_Profiler_FlushCounterData_Params {
    pub structSize: usize,
    pub pPriv: *mut ::std::os::raw::c_void,
    pub ctx: CUcontext,
    pub numRangesDropped: usize,
    pub numTraceBytesDropped: usize,
}
impl Default for CUpti_Profiler_FlushCounterData_Params {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_Profiler_PushRange_Params {
    pub structSize: usize,
    pub pPriv: *mut ::std::os::raw::c_void,
    pub ctx: CUcontext,
    pub pRangeName: *const ::std::os::raw::c_char,
    pub rangeNameLength: usize,
}
impl Default for CUpti_Profiler_PushRange_Params {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_Profiler_PopRange_Params {
    pub structSize: usize,
    pub pPriv: *mut ::std::os::raw::c_void,
    pub ctx: CUcontext,
}
impl Default for CUpti_Profiler_PopRange_Params {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_Profiler_GetCounterAvailability_Params {
    pub structSize: usize,
    pub pPriv: *mut ::std::os::raw::c_void,
    pub ctx: CUcontext,
    pub counterAvailabilityImageSize: usize,
    pub pCounterAvailabilityImage: *mut u8,
    pub bAllowDeviceLevelCounters: u8,
}
impl Default for CUpti_Profiler_GetCounterAvailability_Params {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
pub const CUPTI_PROFILER_CONFIGURATION_UNKNOWN: CUpti_Profiler_Support_Level = 0;
pub const CUPTI_PROFILER_CONFIGURATION_UNSUPPORTED: CUpti_Profiler_Support_Level = 1;
pub const CUPTI_PROFILER_CONFIGURATION_DISABLED: CUpti_Profiler_Support_Level = 2;
pub const CUPTI_PROFILER_CONFIGURATION_SUPPORTED: CUpti_Profiler_Support_Level = 3;
pub const CUPTI_PROFILER_CONFIGURATION_LIMITED_SUPPORT: CUpti_Profiler_Support_Level = 4;
pub type CUpti_Profiler_Support_Level = ::std::os::raw::c_int;
pub const CUPTI_PROFILER_RANGE_PROFILING: CUpti_Profiler_API = 0;
pub const CUPTI_PROFILER_PC_SAMPLING: CUpti_Profiler_API = 1;
pub const CUPTI_PROFILER_SASS_METRICS: CUpti_Profiler_API = 2;
pub const CUPTI_PROFILER_PM_SAMPLING: CUpti_Profiler_API = 3;
pub const CUPTI_PROFILER_UNKNOWN: CUpti_Profiler_API = 4;
pub type CUpti_Profiler_API = ::std::os::raw::c_int;
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_Profiler_DeviceSupported_Params {
    pub structSize: usize,
    pub pPriv: *mut ::std::os::raw::c_void,
    pub cuDevice: CUdevice,
    pub isSupported: CUpti_Profiler_Support_Level,
    pub architecture: CUpti_Profiler_Support_Level,
    pub sli: CUpti_Profiler_Support_Level,
    pub vGpu: CUpti_Profiler_Support_Level,
    pub confidentialCompute: CUpti_Profiler_Support_Level,
    pub cmp: CUpti_Profiler_Support_Level,
    pub wsl: CUpti_Profiler_Support_Level,
    pub api: CUpti_Profiler_API,
    pub sku: CUpti_Profiler_Support_Level,
}
impl Default for CUpti_Profiler_DeviceSupported_Params {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
pub const CUPTI_CLOCK_CONTROL_MODE_BASE: CUpti_ClockControl_Mode = 1;
pub const CUPTI_CLOCK_CONTROL_MODE_BOOST: CUpti_ClockControl_Mode = 2;
pub const CUPTI_CLOCK_CONTROL_MODE_FORCE_INT: CUpti_ClockControl_Mode = 2147483647;
pub type CUpti_ClockControl_Mode = ::std::os::raw::c_int;
pub const CUPTI_CLOCK_CONTROL_STATUS_UNLOCKED: CUpti_ClockControl_Status = 1;
pub const CUPTI_CLOCK_CONTROL_STATUS_LOCKED: CUpti_ClockControl_Status = 2;
pub const CUPTI_CLOCK_CONTROL_STATUS_LOCKED_TO_FLOOR: CUpti_ClockControl_Status = 3;
pub const CUPTI_CLOCK_CONTROL_STATUS_BOOST_ENABLED: CUpti_ClockControl_Status = 4;
pub const CUPTI_CLOCK_CONTROL_STATUS_BOOST_DISABLED: CUpti_ClockControl_Status = 5;
pub const CUPTI_CLOCK_CONTROL_STATUS_FORCE_INT: CUpti_ClockControl_Status = 2147483647;
pub type CUpti_ClockControl_Status = ::std::os::raw::c_int;
pub const CUPTI_METRIC_TYPE_COUNTER: CUpti_MetricType = 0;
pub const CUPTI_METRIC_TYPE_RATIO: CUpti_MetricType = 1;
pub const CUPTI_METRIC_TYPE_THROUGHPUT: CUpti_MetricType = 2;
pub const CUPTI_METRIC_TYPE__COUNT: CUpti_MetricType = 3;
pub type CUpti_MetricType = ::std::os::raw::c_int;
pub const CUPTI_METRIC_COLLECTION_SCOPE_CONTEXT: CUpti_MetricCollectionScope = 0;
pub const CUPTI_METRIC_COLLECTION_SCOPE_DEVICE: CUpti_MetricCollectionScope = 1;
pub const CUPTI_METRIC_COLLECTION_SCOPE_INVALID: CUpti_MetricCollectionScope = 2;
pub type CUpti_MetricCollectionScope = ::std::os::raw::c_int;
pub const CUPTI_PROFILER_TYPE_RANGE_PROFILER: CUpti_ProfilerType = 0;
pub const CUPTI_PROFILER_TYPE_PM_SAMPLING: CUpti_ProfilerType = 1;
pub const CUPTI_PROFILER_TYPE_PROFILER_INVALID: CUpti_ProfilerType = 2;
pub type CUpti_ProfilerType = ::std::os::raw::c_int;
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_Profiler_Host_Object {
    _unused: [u8; 0],
}
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_Profiler_Host_Initialize_Params {
    pub structSize: usize,
    pub pPriv: *mut ::std::os::raw::c_void,
    pub profilerType: CUpti_ProfilerType,
    pub pChipName: *const ::std::os::raw::c_char,
    pub pCounterAvailabilityImage: *const u8,
    pub pHostObject: *mut CUpti_Profiler_Host_Object,
    pub pSinglePassMetricSetName: *const ::std::os::raw::c_char,
}
impl Default for CUpti_Profiler_Host_Initialize_Params {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_Profiler_Host_Deinitialize_Params {
    pub structSize: usize,
    pub pPriv: *mut ::std::os::raw::c_void,
    pub pHostObject: *mut CUpti_Profiler_Host_Object,
}
impl Default for CUpti_Profiler_Host_Deinitialize_Params {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_Profiler_Host_GetSupportedChips_Params {
    pub structSize: usize,
    pub pPriv: *mut ::std::os::raw::c_void,
    pub numChips: usize,
    pub ppChipNames: *const *const ::std::os::raw::c_char,
}
impl Default for CUpti_Profiler_Host_GetSupportedChips_Params {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_Profiler_Host_GetBaseMetrics_Params {
    pub structSize: usize,
    pub pPriv: *mut ::std::os::raw::c_void,
    pub pHostObject: *mut CUpti_Profiler_Host_Object,
    pub metricType: CUpti_MetricType,
    pub ppMetricNames: *mut *const ::std::os::raw::c_char,
    pub numMetrics: usize,
}
impl Default for CUpti_Profiler_Host_GetBaseMetrics_Params {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_Profiler_Host_GetSubMetrics_Params {
    pub structSize: usize,
    pub pPriv: *mut ::std::os::raw::c_void,
    pub pHostObject: *mut CUpti_Profiler_Host_Object,
    pub metricType: CUpti_MetricType,
    pub pMetricName: *const ::std::os::raw::c_char,
    pub numOfSubmetrics: usize,
    pub ppSubMetrics: *mut *const ::std::os::raw::c_char,
}
impl Default for CUpti_Profiler_Host_GetSubMetrics_Params {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_Profiler_Host_GetMetricProperties_Params {
    pub structSize: usize,
    pub pPriv: *mut ::std::os::raw::c_void,
    pub pHostObject: *mut CUpti_Profiler_Host_Object,
    pub pMetricName: *const ::std::os::raw::c_char,
    pub pDescription: *const ::std::os::raw::c_char,
    pub pHwUnit: *const ::std::os::raw::c_char,
    pub pDimUnit: *const ::std::os::raw::c_char,
    pub metricType: CUpti_MetricType,
    pub metricCollectionScope: CUpti_MetricCollectionScope,
}
impl Default for CUpti_Profiler_Host_GetMetricProperties_Params {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_Profiler_Host_GetRangeName_Params {
    pub structSize: usize,
    pub pPriv: *mut ::std::os::raw::c_void,
    pub pCounterDataImage: *const u8,
    pub counterDataImageSize: usize,
    pub rangeIndex: usize,
    pub delimiter: *const ::std::os::raw::c_char,
    pub pRangeName: *const ::std::os::raw::c_char,
}
impl Default for CUpti_Profiler_Host_GetRangeName_Params {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_Profiler_Host_EvaluateToGpuValues_Params {
    pub structSize: usize,
    pub pPriv: *mut ::std::os::raw::c_void,
    pub pHostObject: *mut CUpti_Profiler_Host_Object,
    pub pCounterDataImage: *const u8,
    pub counterDataImageSize: usize,
    pub rangeIndex: usize,
    pub ppMetricNames: *mut *const ::std::os::raw::c_char,
    pub numMetrics: usize,
    pub pMetricValues: *mut f64,
}
impl Default for CUpti_Profiler_Host_EvaluateToGpuValues_Params {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_Profiler_Host_ConfigAddMetrics_Params {
    pub structSize: usize,
    pub pPriv: *mut ::std::os::raw::c_void,
    pub pHostObject: *mut CUpti_Profiler_Host_Object,
    pub ppMetricNames: *mut *const ::std::os::raw::c_char,
    pub numMetrics: usize,
}
impl Default for CUpti_Profiler_Host_ConfigAddMetrics_Params {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_Profiler_Host_GetConfigImageSize_Params {
    pub structSize: usize,
    pub pPriv: *mut ::std::os::raw::c_void,
    pub pHostObject: *mut CUpti_Profiler_Host_Object,
    pub configImageSize: usize,
}
impl Default for CUpti_Profiler_Host_GetConfigImageSize_Params {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_Profiler_Host_GetConfigImage_Params {
    pub structSize: usize,
    pub pPriv: *mut ::std::os::raw::c_void,
    pub pHostObject: *mut CUpti_Profiler_Host_Object,
    pub configImageSize: usize,
    pub pConfigImage: *mut u8,
}
impl Default for CUpti_Profiler_Host_GetConfigImage_Params {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_Profiler_Host_GetNumOfPasses_Params {
    pub structSize: usize,
    pub pPriv: *mut ::std::os::raw::c_void,
    pub configImageSize: usize,
    pub pConfigImage: *mut u8,
    pub numOfPasses: usize,
}
impl Default for CUpti_Profiler_Host_GetNumOfPasses_Params {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_Profiler_Host_GetMaxNumHardwareMetricsPerPass_Params {
    pub structSize: usize,
    pub pPriv: *mut ::std::os::raw::c_void,
    pub profilerType: CUpti_ProfilerType,
    pub pChipName: *const ::std::os::raw::c_char,
    pub pCounterAvailabilityImage: *mut u8,
    pub maxMetricsPerPass: usize,
}
impl Default for CUpti_Profiler_Host_GetMaxNumHardwareMetricsPerPass_Params {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_Profiler_Host_GetSinglePassSets_Params {
    pub structSize: usize,
    pub pPriv: *mut ::std::os::raw::c_void,
    pub pChipName: *const ::std::os::raw::c_char,
    pub numOfSinglePassSets: usize,
    pub ppSinglePassSets: *mut *const ::std::os::raw::c_char,
}
impl Default for CUpti_Profiler_Host_GetSinglePassSets_Params {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_Profiler_Host_GetMetricsInSinglePassSet_Params {
    pub structSize: usize,
    pub pPriv: *mut ::std::os::raw::c_void,
    pub pChipName: *const ::std::os::raw::c_char,
    pub pSinglePassSetName: *const ::std::os::raw::c_char,
    pub numOfMetricsInSinglePassSet: usize,
    pub metricsBufferSize: usize,
    pub pMetricsIndicesBuffer: *mut usize,
    pub pMetricsBuffer: *mut u8,
}
impl Default for CUpti_Profiler_Host_GetMetricsInSinglePassSet_Params {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_Profiler_Host_SetDevicePartitionInfo_Params {
    pub structSize: usize,
    pub pPriv: *mut ::std::os::raw::c_void,
    pub pHostObject: *mut CUpti_Profiler_Host_Object,
    pub pDevicePartitionInfo: *mut u8,
    pub devicePartitionInfoSize: usize,
}
impl Default for CUpti_Profiler_Host_SetDevicePartitionInfo_Params {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_RangeProfiler_Object {
    _unused: [u8; 0],
}
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_RangeProfiler_SetConfig_Params {
    pub structSize: usize,
    pub pPriv: *mut ::std::os::raw::c_void,
    pub pRangeProfilerObject: *mut CUpti_RangeProfiler_Object,
    pub configSize: usize,
    pub pConfig: *const u8,
    pub counterDataImageSize: usize,
    pub pCounterDataImage: *mut u8,
    pub range: CUpti_ProfilerRange,
    pub replayMode: CUpti_ProfilerReplayMode,
    pub maxRangesPerPass: usize,
    pub numNestingLevels: u16,
    pub minNestingLevel: u16,
    pub passIndex: usize,
    pub targetNestingLevel: u16,
}
impl Default for CUpti_RangeProfiler_SetConfig_Params {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
pub const CUPTI_CACHE_CONTROL_MODE_NONE: CUpti_CacheControl_Mode = 0;
pub const CUPTI_CACHE_CONTROL_MODE_ALL: CUpti_CacheControl_Mode = 1;
pub const CUPTI_CACHE_CONTROL_MODE_L2: CUpti_CacheControl_Mode = 2;
pub const CUPTI_CACHE_CONTROL_MODE_FORCE_INT: CUpti_CacheControl_Mode = 2147483647;
pub type CUpti_CacheControl_Mode = ::std::os::raw::c_int;
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_RangeProfiler_Enable_Params {
    pub structSize: usize,
    pub pPriv: *mut ::std::os::raw::c_void,
    pub ctx: CUcontext,
    pub pRangeProfilerObject: *mut CUpti_RangeProfiler_Object,
    pub cacheControlMode: CUpti_CacheControl_Mode,
}
impl Default for CUpti_RangeProfiler_Enable_Params {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_RangeProfiler_Disable_Params {
    pub structSize: usize,
    pub pPriv: *mut ::std::os::raw::c_void,
    pub pRangeProfilerObject: *mut CUpti_RangeProfiler_Object,
}
impl Default for CUpti_RangeProfiler_Disable_Params {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_RangeProfiler_Start_Params {
    pub structSize: usize,
    pub pPriv: *mut ::std::os::raw::c_void,
    pub pRangeProfilerObject: *mut CUpti_RangeProfiler_Object,
}
impl Default for CUpti_RangeProfiler_Start_Params {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_RangeProfiler_Stop_Params {
    pub structSize: usize,
    pub pPriv: *mut ::std::os::raw::c_void,
    pub pRangeProfilerObject: *mut CUpti_RangeProfiler_Object,
    pub passIndex: usize,
    pub targetNestingLevel: usize,
    pub isAllPassSubmitted: u8,
}
impl Default for CUpti_RangeProfiler_Stop_Params {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_RangeProfiler_PushRange_Params {
    pub structSize: usize,
    pub pPriv: *mut ::std::os::raw::c_void,
    pub pRangeProfilerObject: *mut CUpti_RangeProfiler_Object,
    pub pRangeName: *const ::std::os::raw::c_char,
}
impl Default for CUpti_RangeProfiler_PushRange_Params {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_RangeProfiler_PopRange_Params {
    pub structSize: usize,
    pub pPriv: *mut ::std::os::raw::c_void,
    pub pRangeProfilerObject: *mut CUpti_RangeProfiler_Object,
}
impl Default for CUpti_RangeProfiler_PopRange_Params {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_RangeProfiler_DecodeData_Params {
    pub structSize: usize,
    pub pPriv: *mut ::std::os::raw::c_void,
    pub pRangeProfilerObject: *mut CUpti_RangeProfiler_Object,
    pub numOfRangeDropped: usize,
}
impl Default for CUpti_RangeProfiler_DecodeData_Params {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_RangeProfiler_GetCounterDataSize_Params {
    pub structSize: usize,
    pub pPriv: *mut ::std::os::raw::c_void,
    pub pRangeProfilerObject: *mut CUpti_RangeProfiler_Object,
    pub pMetricNames: *mut *const ::std::os::raw::c_char,
    pub numMetrics: usize,
    pub maxNumOfRanges: usize,
    pub maxNumRangeTreeNodes: u32,
    pub counterDataSize: usize,
}
impl Default for CUpti_RangeProfiler_GetCounterDataSize_Params {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_RangeProfiler_CounterDataImage_Initialize_Params {
    pub structSize: usize,
    pub pPriv: *mut ::std::os::raw::c_void,
    pub pRangeProfilerObject: *mut CUpti_RangeProfiler_Object,
    pub counterDataSize: usize,
    pub pCounterData: *mut u8,
}
impl Default for CUpti_RangeProfiler_CounterDataImage_Initialize_Params {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_RangeProfiler_GetCounterDataInfo_Params {
    pub structSize: usize,
    pub pPriv: *mut ::std::os::raw::c_void,
    pub pCounterDataImage: *const u8,
    pub counterDataImageSize: usize,
    pub numTotalRanges: usize,
}
impl Default for CUpti_RangeProfiler_GetCounterDataInfo_Params {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_RangeProfiler_CounterData_GetRangeInfo_Params {
    pub structSize: usize,
    pub pPriv: *mut ::std::os::raw::c_void,
    pub pCounterDataImage: *const u8,
    pub counterDataImageSize: usize,
    pub rangeIndex: usize,
    pub rangeDelimiter: *const ::std::os::raw::c_char,
    pub rangeName: *const ::std::os::raw::c_char,
}
impl Default for CUpti_RangeProfiler_CounterData_GetRangeInfo_Params {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_RangeProfiler_GetDevicePartitionInfo_Params {
    pub structSize: usize,
    pub pPriv: *mut ::std::os::raw::c_void,
    pub pRangeProfilerObject: *mut CUpti_RangeProfiler_Object,
    pub devicePartitionInfoSize: usize,
    pub pDevicePartitionInfo: *mut u8,
}
impl Default for CUpti_RangeProfiler_GetDevicePartitionInfo_Params {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
pub const CUPTI_SASS_METRICS_OUTPUT_GRANULARITY_GPU: CUpti_SassMetrics_OutputGranularity = 0;
pub const CUPTI_SASS_METRICS_OUTPUT_GRANULARITY_SM: CUpti_SassMetrics_OutputGranularity = 1;
pub const CUPTI_SASS_METRICS_OUTPUT_GRANULARITY_SMSP: CUpti_SassMetrics_OutputGranularity = 2;
pub const CUPTI_SASS_METRICS_OUTPUT_GRANULARITY_INVALID: CUpti_SassMetrics_OutputGranularity = 3;
pub type CUpti_SassMetrics_OutputGranularity = ::std::os::raw::c_int;
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_SassMetrics_MetricDetails {
    pub metricId: u64,
    pub pMetricName: *const ::std::os::raw::c_char,
    pub pMetricDescription: *const ::std::os::raw::c_char,
}
impl Default for CUpti_SassMetrics_MetricDetails {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_SassMetrics_GetNumOfMetrics_Params {
    pub structSize: usize,
    pub pPriv: *mut ::std::os::raw::c_void,
    pub pChipName: *const ::std::os::raw::c_char,
    pub numOfMetrics: usize,
}
impl Default for CUpti_SassMetrics_GetNumOfMetrics_Params {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_SassMetrics_GetMetrics_Params {
    pub structSize: usize,
    pub pPriv: *mut ::std::os::raw::c_void,
    pub pChipName: *const ::std::os::raw::c_char,
    pub numOfMetrics: usize,
    pub pMetricsList: *mut CUpti_SassMetrics_MetricDetails,
}
impl Default for CUpti_SassMetrics_GetMetrics_Params {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_SassMetrics_GetProperties_Params {
    pub structSize: usize,
    pub pPriv: *mut ::std::os::raw::c_void,
    pub pChipName: *const ::std::os::raw::c_char,
    pub pMetricName: *const ::std::os::raw::c_char,
    pub metric: CUpti_SassMetrics_MetricDetails,
}
impl Default for CUpti_SassMetrics_GetProperties_Params {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
#[repr(C)]
#[derive(Debug, Default, Copy, Clone)]
pub struct CUpti_SassMetrics_Config {
    pub metricId: u64,
    pub outputGranularity: u8,
}
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_SassMetricsSetConfig_Params {
    pub structSize: usize,
    pub pPriv: *mut ::std::os::raw::c_void,
    pub numOfMetricConfig: usize,
    pub pConfigs: *mut CUpti_SassMetrics_Config,
    pub deviceIndex: u32,
}
impl Default for CUpti_SassMetricsSetConfig_Params {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_SassMetricsUnsetConfig_Params {
    pub structSize: usize,
    pub pPriv: *mut ::std::os::raw::c_void,
    pub deviceIndex: u32,
}
impl Default for CUpti_SassMetricsUnsetConfig_Params {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_SassMetricsEnable_Params {
    pub structSize: usize,
    pub pPriv: *mut ::std::os::raw::c_void,
    pub ctx: CUcontext,
    pub enableLazyPatching: u8,
}
impl Default for CUpti_SassMetricsEnable_Params {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_SassMetricsDisable_Params {
    pub structSize: usize,
    pub pPriv: *mut ::std::os::raw::c_void,
    pub ctx: CUcontext,
    pub numOfDroppedRecords: usize,
}
impl Default for CUpti_SassMetricsDisable_Params {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_SassMetricsGetDataProperties_Params {
    pub structSize: usize,
    pub pPriv: *mut ::std::os::raw::c_void,
    pub ctx: CUcontext,
    pub numOfPatchedInstructionRecords: usize,
    pub numOfInstances: usize,
}
impl Default for CUpti_SassMetricsGetDataProperties_Params {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
#[repr(C)]
#[derive(Debug, Default, Copy, Clone)]
pub struct CUpti_SassMetrics_InstanceValue {
    pub metricId: u64,
    pub value: u64,
}
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_SassMetrics_Data {
    pub structSize: usize,
    pub pPriv: *mut ::std::os::raw::c_void,
    pub cubinCrc: u32,
    pub functionIndex: u32,
    pub functionName: *const ::std::os::raw::c_char,
    pub pcOffset: u32,
    pub pInstanceValues: *mut CUpti_SassMetrics_InstanceValue,
}
impl Default for CUpti_SassMetrics_Data {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_SassMetricsFlushData_Params {
    pub structSize: usize,
    pub pPriv: *mut ::std::os::raw::c_void,
    pub ctx: CUcontext,
    pub numOfPatchedInstructionRecords: usize,
    pub numOfInstances: usize,
    pub pMetricsData: *mut CUpti_SassMetrics_Data,
}
impl Default for CUpti_SassMetricsFlushData_Params {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
pub const CUPTI_CHECKPOINT_OPT_NONE: CUpti_CheckpointOptimizations = 0;
pub const CUPTI_CHECKPOINT_OPT_TRANSFER: CUpti_CheckpointOptimizations = 1;
pub type CUpti_CheckpointOptimizations = ::std::os::raw::c_int;
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_Checkpoint {
    pub structSize: usize,
    pub ctx: CUcontext,
    pub reserveDeviceMB: usize,
    pub reserveHostMB: usize,
    pub allowOverwrite: u8,
    pub optimizations: u8,
    pub pPriv: *mut ::std::os::raw::c_void,
}
impl Default for CUpti_Checkpoint {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct CUpti_Device_GetChipName_Params {
    pub structSize: usize,
    pub pPriv: *mut ::std::os::raw::c_void,
    pub deviceIndex: usize,
    pub pChipName: *const ::std::os::raw::c_char,
}
impl Default for CUpti_Device_GetChipName_Params {
    fn default() -> Self {
        let mut s = ::std::mem::MaybeUninit::<Self>::uninit();
        unsafe {
            ::std::ptr::write_bytes(s.as_mut_ptr(), 0, 1);
            s.assume_init()
        }
    }
}
pub struct CuptiLib {
    __library: ::libloading::Library,
    pub cuptiGetResultString: Result<
        unsafe extern "C" fn(
            result: CUptiResult,
            str_: *mut *const ::std::os::raw::c_char,
        ) -> CUptiResult,
        ::libloading::Error,
    >,
    pub cuptiGetErrorMessage: Result<
        unsafe extern "C" fn(
            result: CUptiResult,
            str_: *mut *const ::std::os::raw::c_char,
        ) -> CUptiResult,
        ::libloading::Error,
    >,
    pub cuptiGetVersion:
        Result<unsafe extern "C" fn(version: *mut u32) -> CUptiResult, ::libloading::Error>,
    pub cuptiSupportedDomains: Result<
        unsafe extern "C" fn(
            domainCount: *mut usize,
            domainTable: *mut CUpti_DomainTable,
        ) -> CUptiResult,
        ::libloading::Error,
    >,
    pub cuptiSubscribe: Result<
        unsafe extern "C" fn(
            subscriber: *mut CUpti_SubscriberHandle,
            callback: CUpti_CallbackFunc,
            userdata: *mut ::std::os::raw::c_void,
        ) -> CUptiResult,
        ::libloading::Error,
    >,
    pub cuptiSubscribe_v2: Result<
        unsafe extern "C" fn(
            subscriber: *mut CUpti_SubscriberHandle,
            callback: CUpti_CallbackFunc,
            userdata: *mut ::std::os::raw::c_void,
            pParams: *mut CUpti_SubscriberParams,
        ) -> CUptiResult,
        ::libloading::Error,
    >,
    pub cuptiUnsubscribe: Result<
        unsafe extern "C" fn(subscriber: CUpti_SubscriberHandle) -> CUptiResult,
        ::libloading::Error,
    >,
    pub cuptiGetCallbackState: Result<
        unsafe extern "C" fn(
            enable: *mut u32,
            subscriber: CUpti_SubscriberHandle,
            domain: CUpti_CallbackDomain,
            cbid: CUpti_CallbackId,
        ) -> CUptiResult,
        ::libloading::Error,
    >,
    pub cuptiGetEnabledCallbacks: Result<
        unsafe extern "C" fn(
            subscriber: CUpti_SubscriberHandle,
            domain: CUpti_CallbackDomain,
            buffer: *mut CUpti_CallbackId,
            bufferSize: *mut u32,
            enabledCallbacksCount: *mut u32,
        ) -> CUptiResult,
        ::libloading::Error,
    >,
    pub cuptiEnableCallback: Result<
        unsafe extern "C" fn(
            enable: u32,
            subscriber: CUpti_SubscriberHandle,
            domain: CUpti_CallbackDomain,
            cbid: CUpti_CallbackId,
        ) -> CUptiResult,
        ::libloading::Error,
    >,
    pub cuptiEnableDomain: Result<
        unsafe extern "C" fn(
            enable: u32,
            subscriber: CUpti_SubscriberHandle,
            domain: CUpti_CallbackDomain,
        ) -> CUptiResult,
        ::libloading::Error,
    >,
    pub cuptiEnableAllDomains: Result<
        unsafe extern "C" fn(enable: u32, subscriber: CUpti_SubscriberHandle) -> CUptiResult,
        ::libloading::Error,
    >,
    pub cuptiGetCallbackName: Result<
        unsafe extern "C" fn(
            domain: CUpti_CallbackDomain,
            cbid: u32,
            name: *mut *const ::std::os::raw::c_char,
        ) -> CUptiResult,
        ::libloading::Error,
    >,
    pub cuptiSetEventCollectionMode: Result<
        unsafe extern "C" fn(context: CUcontext, mode: CUpti_EventCollectionMode) -> CUptiResult,
        ::libloading::Error,
    >,
    pub cuptiDeviceGetAttribute: Result<
        unsafe extern "C" fn(
            device: CUdevice,
            attrib: CUpti_DeviceAttribute,
            valueSize: *mut usize,
            value: *mut ::std::os::raw::c_void,
        ) -> CUptiResult,
        ::libloading::Error,
    >,
    pub cuptiDeviceGetNumEventDomains: Result<
        unsafe extern "C" fn(device: CUdevice, numDomains: *mut u32) -> CUptiResult,
        ::libloading::Error,
    >,
    pub cuptiDeviceEnumEventDomains: Result<
        unsafe extern "C" fn(
            device: CUdevice,
            arraySizeBytes: *mut usize,
            domainArray: *mut CUpti_EventDomainID,
        ) -> CUptiResult,
        ::libloading::Error,
    >,
    pub cuptiDeviceGetEventDomainAttribute: Result<
        unsafe extern "C" fn(
            device: CUdevice,
            eventDomain: CUpti_EventDomainID,
            attrib: CUpti_EventDomainAttribute,
            valueSize: *mut usize,
            value: *mut ::std::os::raw::c_void,
        ) -> CUptiResult,
        ::libloading::Error,
    >,
    pub cuptiGetNumEventDomains:
        Result<unsafe extern "C" fn(numDomains: *mut u32) -> CUptiResult, ::libloading::Error>,
    pub cuptiEnumEventDomains: Result<
        unsafe extern "C" fn(
            arraySizeBytes: *mut usize,
            domainArray: *mut CUpti_EventDomainID,
        ) -> CUptiResult,
        ::libloading::Error,
    >,
    pub cuptiEventDomainGetAttribute: Result<
        unsafe extern "C" fn(
            eventDomain: CUpti_EventDomainID,
            attrib: CUpti_EventDomainAttribute,
            valueSize: *mut usize,
            value: *mut ::std::os::raw::c_void,
        ) -> CUptiResult,
        ::libloading::Error,
    >,
    pub cuptiEventDomainGetNumEvents: Result<
        unsafe extern "C" fn(eventDomain: CUpti_EventDomainID, numEvents: *mut u32) -> CUptiResult,
        ::libloading::Error,
    >,
    pub cuptiEventDomainEnumEvents: Result<
        unsafe extern "C" fn(
            eventDomain: CUpti_EventDomainID,
            arraySizeBytes: *mut usize,
            eventArray: *mut CUpti_EventID,
        ) -> CUptiResult,
        ::libloading::Error,
    >,
    pub cuptiEventGetAttribute: Result<
        unsafe extern "C" fn(
            event: CUpti_EventID,
            attrib: CUpti_EventAttribute,
            valueSize: *mut usize,
            value: *mut ::std::os::raw::c_void,
        ) -> CUptiResult,
        ::libloading::Error,
    >,
    pub cuptiEventGetIdFromName: Result<
        unsafe extern "C" fn(
            device: CUdevice,
            eventName: *const ::std::os::raw::c_char,
            event: *mut CUpti_EventID,
        ) -> CUptiResult,
        ::libloading::Error,
    >,
    pub cuptiEventGroupCreate: Result<
        unsafe extern "C" fn(
            context: CUcontext,
            eventGroup: *mut CUpti_EventGroup,
            flags: u32,
        ) -> CUptiResult,
        ::libloading::Error,
    >,
    pub cuptiEventGroupDestroy: Result<
        unsafe extern "C" fn(eventGroup: CUpti_EventGroup) -> CUptiResult,
        ::libloading::Error,
    >,
    pub cuptiEventGroupGetAttribute: Result<
        unsafe extern "C" fn(
            eventGroup: CUpti_EventGroup,
            attrib: CUpti_EventGroupAttribute,
            valueSize: *mut usize,
            value: *mut ::std::os::raw::c_void,
        ) -> CUptiResult,
        ::libloading::Error,
    >,
    pub cuptiEventGroupSetAttribute: Result<
        unsafe extern "C" fn(
            eventGroup: CUpti_EventGroup,
            attrib: CUpti_EventGroupAttribute,
            valueSize: usize,
            value: *mut ::std::os::raw::c_void,
        ) -> CUptiResult,
        ::libloading::Error,
    >,
    pub cuptiEventGroupAddEvent: Result<
        unsafe extern "C" fn(eventGroup: CUpti_EventGroup, event: CUpti_EventID) -> CUptiResult,
        ::libloading::Error,
    >,
    pub cuptiEventGroupRemoveEvent: Result<
        unsafe extern "C" fn(eventGroup: CUpti_EventGroup, event: CUpti_EventID) -> CUptiResult,
        ::libloading::Error,
    >,
    pub cuptiEventGroupRemoveAllEvents: Result<
        unsafe extern "C" fn(eventGroup: CUpti_EventGroup) -> CUptiResult,
        ::libloading::Error,
    >,
    pub cuptiEventGroupResetAllEvents: Result<
        unsafe extern "C" fn(eventGroup: CUpti_EventGroup) -> CUptiResult,
        ::libloading::Error,
    >,
    pub cuptiEventGroupEnable: Result<
        unsafe extern "C" fn(eventGroup: CUpti_EventGroup) -> CUptiResult,
        ::libloading::Error,
    >,
    pub cuptiEventGroupDisable: Result<
        unsafe extern "C" fn(eventGroup: CUpti_EventGroup) -> CUptiResult,
        ::libloading::Error,
    >,
    pub cuptiEventGroupReadEvent: Result<
        unsafe extern "C" fn(
            eventGroup: CUpti_EventGroup,
            flags: CUpti_ReadEventFlags,
            event: CUpti_EventID,
            eventValueBufferSizeBytes: *mut usize,
            eventValueBuffer: *mut u64,
        ) -> CUptiResult,
        ::libloading::Error,
    >,
    pub cuptiEventGroupReadAllEvents: Result<
        unsafe extern "C" fn(
            eventGroup: CUpti_EventGroup,
            flags: CUpti_ReadEventFlags,
            eventValueBufferSizeBytes: *mut usize,
            eventValueBuffer: *mut u64,
            eventIdArraySizeBytes: *mut usize,
            eventIdArray: *mut CUpti_EventID,
            numEventIdsRead: *mut usize,
        ) -> CUptiResult,
        ::libloading::Error,
    >,
    pub cuptiEventGroupSetsCreate: Result<
        unsafe extern "C" fn(
            context: CUcontext,
            eventIdArraySizeBytes: usize,
            eventIdArray: *mut CUpti_EventID,
            eventGroupPasses: *mut *mut CUpti_EventGroupSets,
        ) -> CUptiResult,
        ::libloading::Error,
    >,
    pub cuptiEventGroupSetsDestroy: Result<
        unsafe extern "C" fn(eventGroupSets: *mut CUpti_EventGroupSets) -> CUptiResult,
        ::libloading::Error,
    >,
    pub cuptiEventGroupSetEnable: Result<
        unsafe extern "C" fn(eventGroupSet: *mut CUpti_EventGroupSet) -> CUptiResult,
        ::libloading::Error,
    >,
    pub cuptiEventGroupSetDisable: Result<
        unsafe extern "C" fn(eventGroupSet: *mut CUpti_EventGroupSet) -> CUptiResult,
        ::libloading::Error,
    >,
    pub cuptiEnableKernelReplayMode:
        Result<unsafe extern "C" fn(context: CUcontext) -> CUptiResult, ::libloading::Error>,
    pub cuptiDisableKernelReplayMode:
        Result<unsafe extern "C" fn(context: CUcontext) -> CUptiResult, ::libloading::Error>,
    pub cuptiKernelReplaySubscribeUpdate: Result<
        unsafe extern "C" fn(
            updateFunc: CUpti_KernelReplayUpdateFunc,
            customData: *mut ::std::os::raw::c_void,
        ) -> CUptiResult,
        ::libloading::Error,
    >,
    pub cuptiGetNumMetrics:
        Result<unsafe extern "C" fn(numMetrics: *mut u32) -> CUptiResult, ::libloading::Error>,
    pub cuptiEnumMetrics: Result<
        unsafe extern "C" fn(
            arraySizeBytes: *mut usize,
            metricArray: *mut CUpti_MetricID,
        ) -> CUptiResult,
        ::libloading::Error,
    >,
    pub cuptiDeviceGetNumMetrics: Result<
        unsafe extern "C" fn(device: CUdevice, numMetrics: *mut u32) -> CUptiResult,
        ::libloading::Error,
    >,
    pub cuptiDeviceEnumMetrics: Result<
        unsafe extern "C" fn(
            device: CUdevice,
            arraySizeBytes: *mut usize,
            metricArray: *mut CUpti_MetricID,
        ) -> CUptiResult,
        ::libloading::Error,
    >,
    pub cuptiMetricGetAttribute: Result<
        unsafe extern "C" fn(
            metric: CUpti_MetricID,
            attrib: CUpti_MetricAttribute,
            valueSize: *mut usize,
            value: *mut ::std::os::raw::c_void,
        ) -> CUptiResult,
        ::libloading::Error,
    >,
    pub cuptiMetricGetIdFromName: Result<
        unsafe extern "C" fn(
            device: CUdevice,
            metricName: *const ::std::os::raw::c_char,
            metric: *mut CUpti_MetricID,
        ) -> CUptiResult,
        ::libloading::Error,
    >,
    pub cuptiMetricGetNumEvents: Result<
        unsafe extern "C" fn(metric: CUpti_MetricID, numEvents: *mut u32) -> CUptiResult,
        ::libloading::Error,
    >,
    pub cuptiMetricEnumEvents: Result<
        unsafe extern "C" fn(
            metric: CUpti_MetricID,
            eventIdArraySizeBytes: *mut usize,
            eventIdArray: *mut CUpti_EventID,
        ) -> CUptiResult,
        ::libloading::Error,
    >,
    pub cuptiMetricGetNumProperties: Result<
        unsafe extern "C" fn(metric: CUpti_MetricID, numProp: *mut u32) -> CUptiResult,
        ::libloading::Error,
    >,
    pub cuptiMetricEnumProperties: Result<
        unsafe extern "C" fn(
            metric: CUpti_MetricID,
            propIdArraySizeBytes: *mut usize,
            propIdArray: *mut CUpti_MetricPropertyID,
        ) -> CUptiResult,
        ::libloading::Error,
    >,
    pub cuptiMetricGetRequiredEventGroupSets: Result<
        unsafe extern "C" fn(
            context: CUcontext,
            metric: CUpti_MetricID,
            eventGroupSets: *mut *mut CUpti_EventGroupSets,
        ) -> CUptiResult,
        ::libloading::Error,
    >,
    pub cuptiMetricCreateEventGroupSets: Result<
        unsafe extern "C" fn(
            context: CUcontext,
            metricIdArraySizeBytes: usize,
            metricIdArray: *mut CUpti_MetricID,
            eventGroupPasses: *mut *mut CUpti_EventGroupSets,
        ) -> CUptiResult,
        ::libloading::Error,
    >,
    pub cuptiMetricGetValue: Result<
        unsafe extern "C" fn(
            device: CUdevice,
            metric: CUpti_MetricID,
            eventIdArraySizeBytes: usize,
            eventIdArray: *mut CUpti_EventID,
            eventValueArraySizeBytes: usize,
            eventValueArray: *mut u64,
            timeDuration: u64,
            metricValue: *mut CUpti_MetricValue,
        ) -> CUptiResult,
        ::libloading::Error,
    >,
    pub cuptiMetricGetValue2: Result<
        unsafe extern "C" fn(
            metric: CUpti_MetricID,
            eventIdArraySizeBytes: usize,
            eventIdArray: *mut CUpti_EventID,
            eventValueArraySizeBytes: usize,
            eventValueArray: *mut u64,
            propIdArraySizeBytes: usize,
            propIdArray: *mut CUpti_MetricPropertyID,
            propValueArraySizeBytes: usize,
            propValueArray: *mut u64,
            metricValue: *mut CUpti_MetricValue,
        ) -> CUptiResult,
        ::libloading::Error,
    >,
    pub cuptiGetTimestamp:
        Result<unsafe extern "C" fn(timestamp: *mut u64) -> CUptiResult, ::libloading::Error>,
    pub cuptiGetTimestamp_v2: Result<
        unsafe extern "C" fn(
            subscriber: CUpti_SubscriberHandle,
            timestamp: *mut u64,
        ) -> CUptiResult,
        ::libloading::Error,
    >,
    pub cuptiGetContextId: Result<
        unsafe extern "C" fn(context: CUcontext, contextId: *mut u32) -> CUptiResult,
        ::libloading::Error,
    >,
    pub cuptiGetStreamId: Result<
        unsafe extern "C" fn(
            context: CUcontext,
            stream: CUstream,
            streamId: *mut u32,
        ) -> CUptiResult,
        ::libloading::Error,
    >,
    pub cuptiGetStreamIdEx: Result<
        unsafe extern "C" fn(
            context: CUcontext,
            stream: CUstream,
            perThreadStream: u8,
            streamId: *mut u32,
        ) -> CUptiResult,
        ::libloading::Error,
    >,
    pub cuptiGetDeviceId: Result<
        unsafe extern "C" fn(context: CUcontext, deviceId: *mut u32) -> CUptiResult,
        ::libloading::Error,
    >,
    pub cuptiGetGraphNodeId: Result<
        unsafe extern "C" fn(node: CUgraphNode, nodeId: *mut u64) -> CUptiResult,
        ::libloading::Error,
    >,
    pub cuptiGetGraphId: Result<
        unsafe extern "C" fn(graph: CUgraph, pId: *mut u32) -> CUptiResult,
        ::libloading::Error,
    >,
    pub cuptiGetGraphExecId: Result<
        unsafe extern "C" fn(graphExec: CUgraphExec, pId: *mut u32) -> CUptiResult,
        ::libloading::Error,
    >,
    pub cuptiGetCudaEventId: Result<
        unsafe extern "C" fn(event: CUevent, pEventId: *mut u32) -> CUptiResult,
        ::libloading::Error,
    >,
    pub cuptiActivityEnable:
        Result<unsafe extern "C" fn(kind: CUpti_ActivityKind) -> CUptiResult, ::libloading::Error>,
    pub cuptiActivityEnableAndDump:
        Result<unsafe extern "C" fn(kind: CUpti_ActivityKind) -> CUptiResult, ::libloading::Error>,
    pub cuptiActivityDisable:
        Result<unsafe extern "C" fn(kind: CUpti_ActivityKind) -> CUptiResult, ::libloading::Error>,
    pub cuptiActivityEnable_v2: Result<
        unsafe extern "C" fn(
            subscriber: CUpti_SubscriberHandle,
            kind: CUpti_ActivityKind,
            pActivityConfig: *mut CUpti_ActivityConfig,
        ) -> CUptiResult,
        ::libloading::Error,
    >,
    pub cuptiActivityDisable_v2: Result<
        unsafe extern "C" fn(
            subscriber: CUpti_SubscriberHandle,
            kind: CUpti_ActivityKind,
            pActivityConfig: *mut CUpti_ActivityConfig,
        ) -> CUptiResult,
        ::libloading::Error,
    >,
    pub cuptiActivityEnableAndDump_v2: Result<
        unsafe extern "C" fn(
            subscriber: CUpti_SubscriberHandle,
            kind: CUpti_ActivityKind,
            activityConfig: *mut CUpti_ActivityConfig,
        ) -> CUptiResult,
        ::libloading::Error,
    >,
    pub cuptiActivityGetEnabledKinds: Result<
        unsafe extern "C" fn(
            subscriber: CUpti_SubscriberHandle,
            buffer: *mut CUpti_ActivityKind,
            bufferSize: *mut u32,
            enabledKindsCount: *mut u32,
        ) -> CUptiResult,
        ::libloading::Error,
    >,
    pub cuptiActivityGetStructSize: Result<
        unsafe extern "C" fn(
            activityKind: CUpti_ActivityKind,
            version: u32,
            activityStructSize: *mut usize,
        ) -> CUptiResult,
        ::libloading::Error,
    >,
    pub cuptiIsTracingSessionRunning:
        Result<unsafe extern "C" fn(isRunning: *mut u8) -> CUptiResult, ::libloading::Error>,
    pub cuptiActivityEnableContext: Result<
        unsafe extern "C" fn(context: CUcontext, kind: CUpti_ActivityKind) -> CUptiResult,
        ::libloading::Error,
    >,
    pub cuptiActivityDisableContext: Result<
        unsafe extern "C" fn(context: CUcontext, kind: CUpti_ActivityKind) -> CUptiResult,
        ::libloading::Error,
    >,
    pub cuptiActivityGetNumDroppedRecords: Result<
        unsafe extern "C" fn(context: CUcontext, streamId: u32, dropped: *mut usize) -> CUptiResult,
        ::libloading::Error,
    >,
    pub cuptiActivityGetNumDroppedRecords_v2: Result<
        unsafe extern "C" fn(
            subscriber: CUpti_SubscriberHandle,
            context: CUcontext,
            streamId: u32,
            dropped: *mut usize,
        ) -> CUptiResult,
        ::libloading::Error,
    >,
    pub cuptiActivityGetNextRecord: Result<
        unsafe extern "C" fn(
            buffer: *mut u8,
            validBufferSizeBytes: usize,
            record: *mut *mut CUpti_Activity,
        ) -> CUptiResult,
        ::libloading::Error,
    >,
    pub cuptiActivityGetNextRecord_v2: Result<
        unsafe extern "C" fn(
            subscriber: CUpti_SubscriberHandle,
            buffer: *mut u8,
            validBufferSizeBytes: usize,
            record: *mut *mut CUpti_Activity,
        ) -> CUptiResult,
        ::libloading::Error,
    >,
    pub cuptiActivityRegisterCallbacks: Result<
        unsafe extern "C" fn(
            funcBufferRequested: CUpti_BuffersCallbackRequestFunc,
            funcBufferCompleted: CUpti_BuffersCallbackCompleteFunc,
        ) -> CUptiResult,
        ::libloading::Error,
    >,
    pub cuptiActivityRegisterCallbacks_v2: Result<
        unsafe extern "C" fn(
            subscriber: CUpti_SubscriberHandle,
            funcBufferRequested: CUpti_BuffersCallbackRequestFunc_v2,
            funcBufferCompleted: CUpti_BuffersCallbackCompleteFunc_v2,
        ) -> CUptiResult,
        ::libloading::Error,
    >,
    pub cuptiActivityFlush: Result<
        unsafe extern "C" fn(context: CUcontext, streamId: u32, flag: u32) -> CUptiResult,
        ::libloading::Error,
    >,
    pub cuptiActivityFlushAll:
        Result<unsafe extern "C" fn(flag: u32) -> CUptiResult, ::libloading::Error>,
    pub cuptiActivityGetAttribute: Result<
        unsafe extern "C" fn(
            attr: CUpti_ActivityAttribute,
            valueSize: *mut usize,
            value: *mut ::std::os::raw::c_void,
        ) -> CUptiResult,
        ::libloading::Error,
    >,
    pub cuptiActivityGetAttribute_v2: Result<
        unsafe extern "C" fn(
            subscriber: CUpti_SubscriberHandle,
            attr: CUpti_ActivityAttribute,
            valueSize: *mut usize,
            value: *mut ::std::os::raw::c_void,
        ) -> CUptiResult,
        ::libloading::Error,
    >,
    pub cuptiActivitySetAttribute: Result<
        unsafe extern "C" fn(
            attr: CUpti_ActivityAttribute,
            valueSize: *mut usize,
            value: *mut ::std::os::raw::c_void,
        ) -> CUptiResult,
        ::libloading::Error,
    >,
    pub cuptiActivitySetAttribute_v2: Result<
        unsafe extern "C" fn(
            subscriber: CUpti_SubscriberHandle,
            attr: CUpti_ActivityAttribute,
            valueSize: *mut usize,
            value: *mut ::std::os::raw::c_void,
        ) -> CUptiResult,
        ::libloading::Error,
    >,
    pub cuptiActivityConfigureUnifiedMemoryCounter: Result<
        unsafe extern "C" fn(
            config: *mut CUpti_ActivityUnifiedMemoryCounterConfig,
            count: u32,
        ) -> CUptiResult,
        ::libloading::Error,
    >,
    pub cuptiGetAutoBoostState: Result<
        unsafe extern "C" fn(
            context: CUcontext,
            state: *mut CUpti_ActivityAutoBoostState,
        ) -> CUptiResult,
        ::libloading::Error,
    >,
    pub cuptiActivityConfigurePCSampling: Result<
        unsafe extern "C" fn(
            ctx: CUcontext,
            config: *mut CUpti_ActivityPCSamplingConfig,
        ) -> CUptiResult,
        ::libloading::Error,
    >,
    pub cuptiGetLastError: Result<unsafe extern "C" fn() -> CUptiResult, ::libloading::Error>,
    pub cuptiSetThreadIdType: Result<
        unsafe extern "C" fn(type_: CUpti_ActivityThreadIdType) -> CUptiResult,
        ::libloading::Error,
    >,
    pub cuptiGetThreadIdType: Result<
        unsafe extern "C" fn(type_: *mut CUpti_ActivityThreadIdType) -> CUptiResult,
        ::libloading::Error,
    >,
    pub cuptiComputeCapabilitySupported: Result<
        unsafe extern "C" fn(
            major: ::std::os::raw::c_int,
            minor: ::std::os::raw::c_int,
            support: *mut ::std::os::raw::c_int,
        ) -> CUptiResult,
        ::libloading::Error,
    >,
    pub cuptiDeviceSupported: Result<
        unsafe extern "C" fn(dev: CUdevice, support: *mut ::std::os::raw::c_int) -> CUptiResult,
        ::libloading::Error,
    >,
    pub cuptiDeviceVirtualizationMode: Result<
        unsafe extern "C" fn(
            dev: CUdevice,
            mode: *mut CUpti_DeviceVirtualizationMode,
        ) -> CUptiResult,
        ::libloading::Error,
    >,
    pub cuptiFinalize: Result<unsafe extern "C" fn() -> CUptiResult, ::libloading::Error>,
    pub cuptiActivityPushExternalCorrelationId: Result<
        unsafe extern "C" fn(kind: CUpti_ExternalCorrelationKind, id: u64) -> CUptiResult,
        ::libloading::Error,
    >,
    pub cuptiActivityPopExternalCorrelationId: Result<
        unsafe extern "C" fn(kind: CUpti_ExternalCorrelationKind, lastId: *mut u64) -> CUptiResult,
        ::libloading::Error,
    >,
    pub cuptiActivityPushExternalCorrelationId_v2: Result<
        unsafe extern "C" fn(
            subscriber: CUpti_SubscriberHandle,
            kind: CUpti_ExternalCorrelationKind,
            id: u64,
        ) -> CUptiResult,
        ::libloading::Error,
    >,
    pub cuptiActivityPopExternalCorrelationId_v2: Result<
        unsafe extern "C" fn(
            subscriber: CUpti_SubscriberHandle,
            kind: CUpti_ExternalCorrelationKind,
            lastId: *mut u64,
        ) -> CUptiResult,
        ::libloading::Error,
    >,
    pub cuptiActivityEnableLatencyTimestamps:
        Result<unsafe extern "C" fn(enable: u8) -> CUptiResult, ::libloading::Error>,
    pub cuptiActivityFlushPeriod:
        Result<unsafe extern "C" fn(time: u32) -> CUptiResult, ::libloading::Error>,
    pub cuptiActivityEnableLaunchAttributes:
        Result<unsafe extern "C" fn(enable: u8) -> CUptiResult, ::libloading::Error>,
    pub cuptiActivityRegisterTimestampCallback: Result<
        unsafe extern "C" fn(funcTimestamp: CUpti_TimestampCallbackFunc) -> CUptiResult,
        ::libloading::Error,
    >,
    pub cuptiActivityEnableDeviceGraph:
        Result<unsafe extern "C" fn(enable: u8) -> CUptiResult, ::libloading::Error>,
    pub cuptiActivityEnableDriverApi: Result<
        unsafe extern "C" fn(cbid: CUpti_CallbackId, enable: u8) -> CUptiResult,
        ::libloading::Error,
    >,
    pub cuptiActivityEnableDriverApi_v2: Result<
        unsafe extern "C" fn(
            subscriber: CUpti_SubscriberHandle,
            cbid: CUpti_CallbackId,
            enable: u8,
        ) -> CUptiResult,
        ::libloading::Error,
    >,
    pub cuptiActivityEnableRuntimeApi: Result<
        unsafe extern "C" fn(cbid: CUpti_CallbackId, enable: u8) -> CUptiResult,
        ::libloading::Error,
    >,
    pub cuptiActivityEnableRuntimeApi_v2: Result<
        unsafe extern "C" fn(
            subscriber: CUpti_SubscriberHandle,
            cbid: CUpti_CallbackId,
            enable: u8,
        ) -> CUptiResult,
        ::libloading::Error,
    >,
    pub cuptiActivityEnableHWTrace:
        Result<unsafe extern "C" fn(enable: u8) -> CUptiResult, ::libloading::Error>,
    pub cuptiActivityEnableAllSyncRecords:
        Result<unsafe extern "C" fn(enable: u8) -> CUptiResult, ::libloading::Error>,
    pub cuptiActivityEnableCudaEventDeviceTimestamps:
        Result<unsafe extern "C" fn(enable: u8) -> CUptiResult, ::libloading::Error>,
    pub cuptiPCSamplingSetConfigurationAttribute: Result<
        unsafe extern "C" fn(pParams: *mut CUpti_PCSamplingConfigurationInfoParams) -> CUptiResult,
        ::libloading::Error,
    >,
    pub cuptiPCSamplingGetConfigurationAttribute: Result<
        unsafe extern "C" fn(pParams: *mut CUpti_PCSamplingConfigurationInfoParams) -> CUptiResult,
        ::libloading::Error,
    >,
    pub cuptiPCSamplingGetData: Result<
        unsafe extern "C" fn(pParams: *mut CUpti_PCSamplingGetDataParams) -> CUptiResult,
        ::libloading::Error,
    >,
    pub cuptiPCSamplingEnable: Result<
        unsafe extern "C" fn(pParams: *mut CUpti_PCSamplingEnableParams) -> CUptiResult,
        ::libloading::Error,
    >,
    pub cuptiPCSamplingDisable: Result<
        unsafe extern "C" fn(pParams: *mut CUpti_PCSamplingDisableParams) -> CUptiResult,
        ::libloading::Error,
    >,
    pub cuptiPCSamplingStart: Result<
        unsafe extern "C" fn(pParams: *mut CUpti_PCSamplingStartParams) -> CUptiResult,
        ::libloading::Error,
    >,
    pub cuptiPCSamplingStop: Result<
        unsafe extern "C" fn(pParams: *mut CUpti_PCSamplingStopParams) -> CUptiResult,
        ::libloading::Error,
    >,
    pub cuptiPCSamplingGetNumStallReasons: Result<
        unsafe extern "C" fn(pParams: *mut CUpti_PCSamplingGetNumStallReasonsParams) -> CUptiResult,
        ::libloading::Error,
    >,
    pub cuptiPCSamplingGetStallReasons: Result<
        unsafe extern "C" fn(pParams: *mut CUpti_PCSamplingGetStallReasonsParams) -> CUptiResult,
        ::libloading::Error,
    >,
    pub cuptiGetSassToSourceCorrelation: Result<
        unsafe extern "C" fn(pParams: *mut CUpti_GetSassToSourceCorrelationParams) -> CUptiResult,
        ::libloading::Error,
    >,
    pub cuptiGetCubinCrc: Result<
        unsafe extern "C" fn(pParams: *mut CUpti_GetCubinCrcParams) -> CUptiResult,
        ::libloading::Error,
    >,
    pub cuptiRegisterComputeCrcCallback: Result<
        unsafe extern "C" fn(funcComputeCubinCrc: CUpti_ComputeCrcCallbackFunc) -> CUptiResult,
        ::libloading::Error,
    >,
    pub cuptiPmSamplingSetConfig: Result<
        unsafe extern "C" fn(pParams: *mut CUpti_PmSampling_SetConfig_Params) -> CUptiResult,
        ::libloading::Error,
    >,
    pub cuptiPmSamplingEnable: Result<
        unsafe extern "C" fn(pParams: *mut CUpti_PmSampling_Enable_Params) -> CUptiResult,
        ::libloading::Error,
    >,
    pub cuptiPmSamplingDisable: Result<
        unsafe extern "C" fn(pParams: *mut CUpti_PmSampling_Disable_Params) -> CUptiResult,
        ::libloading::Error,
    >,
    pub cuptiPmSamplingStart: Result<
        unsafe extern "C" fn(pParams: *mut CUpti_PmSampling_Start_Params) -> CUptiResult,
        ::libloading::Error,
    >,
    pub cuptiPmSamplingStop: Result<
        unsafe extern "C" fn(pParams: *mut CUpti_PmSampling_Stop_Params) -> CUptiResult,
        ::libloading::Error,
    >,
    pub cuptiPmSamplingDecodeData: Result<
        unsafe extern "C" fn(pParams: *mut CUpti_PmSampling_DecodeData_Params) -> CUptiResult,
        ::libloading::Error,
    >,
    pub cuptiPmSamplingGetCounterAvailability: Result<
        unsafe extern "C" fn(
            pParams: *mut CUpti_PmSampling_GetCounterAvailability_Params,
        ) -> CUptiResult,
        ::libloading::Error,
    >,
    pub cuptiPmSamplingGetCounterDataSize: Result<
        unsafe extern "C" fn(
            pParams: *mut CUpti_PmSampling_GetCounterDataSize_Params,
        ) -> CUptiResult,
        ::libloading::Error,
    >,
    pub cuptiPmSamplingCounterDataImageInitialize: Result<
        unsafe extern "C" fn(
            pParams: *mut CUpti_PmSampling_CounterDataImage_Initialize_Params,
        ) -> CUptiResult,
        ::libloading::Error,
    >,
    pub cuptiPmSamplingGetCounterDataInfo: Result<
        unsafe extern "C" fn(
            pParams: *mut CUpti_PmSampling_GetCounterDataInfo_Params,
        ) -> CUptiResult,
        ::libloading::Error,
    >,
    pub cuptiPmSamplingCounterDataGetSampleInfo: Result<
        unsafe extern "C" fn(
            pParams: *mut CUpti_PmSampling_CounterData_GetSampleInfo_Params,
        ) -> CUptiResult,
        ::libloading::Error,
    >,
    pub cuptiProfilerInitialize: Result<
        unsafe extern "C" fn(pParams: *mut CUpti_Profiler_Initialize_Params) -> CUptiResult,
        ::libloading::Error,
    >,
    pub cuptiProfilerDeInitialize: Result<
        unsafe extern "C" fn(pParams: *mut CUpti_Profiler_DeInitialize_Params) -> CUptiResult,
        ::libloading::Error,
    >,
    pub cuptiProfilerCounterDataImageCalculateSize: Result<
        unsafe extern "C" fn(
            pParams: *mut CUpti_Profiler_CounterDataImage_CalculateSize_Params,
        ) -> CUptiResult,
        ::libloading::Error,
    >,
    pub cuptiProfilerCounterDataImageInitialize: Result<
        unsafe extern "C" fn(
            pParams: *mut CUpti_Profiler_CounterDataImage_Initialize_Params,
        ) -> CUptiResult,
        ::libloading::Error,
    >,
    pub cuptiProfilerCounterDataImageCalculateScratchBufferSize: Result<
        unsafe extern "C" fn(
            pParams: *mut CUpti_Profiler_CounterDataImage_CalculateScratchBufferSize_Params,
        ) -> CUptiResult,
        ::libloading::Error,
    >,
    pub cuptiProfilerCounterDataImageInitializeScratchBuffer: Result<
        unsafe extern "C" fn(
            pParams: *mut CUpti_Profiler_CounterDataImage_InitializeScratchBuffer_Params,
        ) -> CUptiResult,
        ::libloading::Error,
    >,
    pub cuptiProfilerBeginSession: Result<
        unsafe extern "C" fn(pParams: *mut CUpti_Profiler_BeginSession_Params) -> CUptiResult,
        ::libloading::Error,
    >,
    pub cuptiProfilerEndSession: Result<
        unsafe extern "C" fn(pParams: *mut CUpti_Profiler_EndSession_Params) -> CUptiResult,
        ::libloading::Error,
    >,
    pub cuptiProfilerSetConfig: Result<
        unsafe extern "C" fn(pParams: *mut CUpti_Profiler_SetConfig_Params) -> CUptiResult,
        ::libloading::Error,
    >,
    pub cuptiProfilerUnsetConfig: Result<
        unsafe extern "C" fn(pParams: *mut CUpti_Profiler_UnsetConfig_Params) -> CUptiResult,
        ::libloading::Error,
    >,
    pub cuptiProfilerBeginPass: Result<
        unsafe extern "C" fn(pParams: *mut CUpti_Profiler_BeginPass_Params) -> CUptiResult,
        ::libloading::Error,
    >,
    pub cuptiProfilerEndPass: Result<
        unsafe extern "C" fn(pParams: *mut CUpti_Profiler_EndPass_Params) -> CUptiResult,
        ::libloading::Error,
    >,
    pub cuptiProfilerEnableProfiling: Result<
        unsafe extern "C" fn(pParams: *mut CUpti_Profiler_EnableProfiling_Params) -> CUptiResult,
        ::libloading::Error,
    >,
    pub cuptiProfilerDisableProfiling: Result<
        unsafe extern "C" fn(pParams: *mut CUpti_Profiler_DisableProfiling_Params) -> CUptiResult,
        ::libloading::Error,
    >,
    pub cuptiProfilerIsPassCollected: Result<
        unsafe extern "C" fn(pParams: *mut CUpti_Profiler_IsPassCollected_Params) -> CUptiResult,
        ::libloading::Error,
    >,
    pub cuptiProfilerFlushCounterData: Result<
        unsafe extern "C" fn(pParams: *mut CUpti_Profiler_FlushCounterData_Params) -> CUptiResult,
        ::libloading::Error,
    >,
    pub cuptiProfilerPushRange: Result<
        unsafe extern "C" fn(pParams: *mut CUpti_Profiler_PushRange_Params) -> CUptiResult,
        ::libloading::Error,
    >,
    pub cuptiProfilerPopRange: Result<
        unsafe extern "C" fn(pParams: *mut CUpti_Profiler_PopRange_Params) -> CUptiResult,
        ::libloading::Error,
    >,
    pub cuptiProfilerGetCounterAvailability: Result<
        unsafe extern "C" fn(
            pParams: *mut CUpti_Profiler_GetCounterAvailability_Params,
        ) -> CUptiResult,
        ::libloading::Error,
    >,
    pub cuptiProfilerDeviceSupported: Result<
        unsafe extern "C" fn(pParams: *mut CUpti_Profiler_DeviceSupported_Params) -> CUptiResult,
        ::libloading::Error,
    >,
    pub cuptiClockControlGetStatus: Result<
        unsafe extern "C" fn(
            ctx: CUcontext,
            pStatus: *mut CUpti_ClockControl_Status,
        ) -> CUptiResult,
        ::libloading::Error,
    >,
    pub cuptiClockControlLock: Result<
        unsafe extern "C" fn(ctx: CUcontext, mode: CUpti_ClockControl_Mode) -> CUptiResult,
        ::libloading::Error,
    >,
    pub cuptiClockControlUnlock: Result<unsafe extern "C" fn() -> CUptiResult, ::libloading::Error>,
    pub cuptiProfilerHostInitialize: Result<
        unsafe extern "C" fn(pParams: *mut CUpti_Profiler_Host_Initialize_Params) -> CUptiResult,
        ::libloading::Error,
    >,
    pub cuptiProfilerHostDeinitialize: Result<
        unsafe extern "C" fn(pParams: *mut CUpti_Profiler_Host_Deinitialize_Params) -> CUptiResult,
        ::libloading::Error,
    >,
    pub cuptiProfilerHostGetSupportedChips: Result<
        unsafe extern "C" fn(
            pParams: *mut CUpti_Profiler_Host_GetSupportedChips_Params,
        ) -> CUptiResult,
        ::libloading::Error,
    >,
    pub cuptiProfilerHostGetBaseMetrics: Result<
        unsafe extern "C" fn(
            pParams: *mut CUpti_Profiler_Host_GetBaseMetrics_Params,
        ) -> CUptiResult,
        ::libloading::Error,
    >,
    pub cuptiProfilerHostGetSubMetrics: Result<
        unsafe extern "C" fn(pParams: *mut CUpti_Profiler_Host_GetSubMetrics_Params) -> CUptiResult,
        ::libloading::Error,
    >,
    pub cuptiProfilerHostGetMetricProperties: Result<
        unsafe extern "C" fn(
            pParams: *mut CUpti_Profiler_Host_GetMetricProperties_Params,
        ) -> CUptiResult,
        ::libloading::Error,
    >,
    pub cuptiProfilerHostGetRangeName: Result<
        unsafe extern "C" fn(pParams: *mut CUpti_Profiler_Host_GetRangeName_Params) -> CUptiResult,
        ::libloading::Error,
    >,
    pub cuptiProfilerHostEvaluateToGpuValues: Result<
        unsafe extern "C" fn(
            pParams: *mut CUpti_Profiler_Host_EvaluateToGpuValues_Params,
        ) -> CUptiResult,
        ::libloading::Error,
    >,
    pub cuptiProfilerHostConfigAddMetrics: Result<
        unsafe extern "C" fn(
            pParams: *mut CUpti_Profiler_Host_ConfigAddMetrics_Params,
        ) -> CUptiResult,
        ::libloading::Error,
    >,
    pub cuptiProfilerHostGetConfigImageSize: Result<
        unsafe extern "C" fn(
            pParams: *mut CUpti_Profiler_Host_GetConfigImageSize_Params,
        ) -> CUptiResult,
        ::libloading::Error,
    >,
    pub cuptiProfilerHostGetConfigImage: Result<
        unsafe extern "C" fn(
            pParams: *mut CUpti_Profiler_Host_GetConfigImage_Params,
        ) -> CUptiResult,
        ::libloading::Error,
    >,
    pub cuptiProfilerHostGetNumOfPasses: Result<
        unsafe extern "C" fn(
            pParams: *mut CUpti_Profiler_Host_GetNumOfPasses_Params,
        ) -> CUptiResult,
        ::libloading::Error,
    >,
    pub cuptiProfilerHostGetMaxNumHardwareMetricsPerPass: Result<
        unsafe extern "C" fn(
            pParams: *mut CUpti_Profiler_Host_GetMaxNumHardwareMetricsPerPass_Params,
        ) -> CUptiResult,
        ::libloading::Error,
    >,
    pub cuptiProfilerHostGetSinglePassSets: Result<
        unsafe extern "C" fn(
            pParams: *mut CUpti_Profiler_Host_GetSinglePassSets_Params,
        ) -> CUptiResult,
        ::libloading::Error,
    >,
    pub cuptiProfilerHostGetMetricsInSinglePassSet: Result<
        unsafe extern "C" fn(
            pParams: *mut CUpti_Profiler_Host_GetMetricsInSinglePassSet_Params,
        ) -> CUptiResult,
        ::libloading::Error,
    >,
    pub cuptiProfilerHostSetDevicePartitionInfo: Result<
        unsafe extern "C" fn(
            pParams: *mut CUpti_Profiler_Host_SetDevicePartitionInfo_Params,
        ) -> CUptiResult,
        ::libloading::Error,
    >,
    pub cuptiRangeProfilerSetConfig: Result<
        unsafe extern "C" fn(pParams: *mut CUpti_RangeProfiler_SetConfig_Params) -> CUptiResult,
        ::libloading::Error,
    >,
    pub cuptiRangeProfilerEnable: Result<
        unsafe extern "C" fn(pParams: *mut CUpti_RangeProfiler_Enable_Params) -> CUptiResult,
        ::libloading::Error,
    >,
    pub cuptiRangeProfilerDisable: Result<
        unsafe extern "C" fn(pParams: *mut CUpti_RangeProfiler_Disable_Params) -> CUptiResult,
        ::libloading::Error,
    >,
    pub cuptiRangeProfilerStart: Result<
        unsafe extern "C" fn(pParams: *mut CUpti_RangeProfiler_Start_Params) -> CUptiResult,
        ::libloading::Error,
    >,
    pub cuptiRangeProfilerStop: Result<
        unsafe extern "C" fn(pParams: *mut CUpti_RangeProfiler_Stop_Params) -> CUptiResult,
        ::libloading::Error,
    >,
    pub cuptiRangeProfilerPushRange: Result<
        unsafe extern "C" fn(pParams: *mut CUpti_RangeProfiler_PushRange_Params) -> CUptiResult,
        ::libloading::Error,
    >,
    pub cuptiRangeProfilerPopRange: Result<
        unsafe extern "C" fn(pParams: *mut CUpti_RangeProfiler_PopRange_Params) -> CUptiResult,
        ::libloading::Error,
    >,
    pub cuptiRangeProfilerDecodeData: Result<
        unsafe extern "C" fn(pParams: *mut CUpti_RangeProfiler_DecodeData_Params) -> CUptiResult,
        ::libloading::Error,
    >,
    pub cuptiRangeProfilerGetCounterDataSize: Result<
        unsafe extern "C" fn(
            pParams: *mut CUpti_RangeProfiler_GetCounterDataSize_Params,
        ) -> CUptiResult,
        ::libloading::Error,
    >,
    pub cuptiRangeProfilerCounterDataImageInitialize: Result<
        unsafe extern "C" fn(
            pParams: *mut CUpti_RangeProfiler_CounterDataImage_Initialize_Params,
        ) -> CUptiResult,
        ::libloading::Error,
    >,
    pub cuptiRangeProfilerGetCounterDataInfo: Result<
        unsafe extern "C" fn(
            pParams: *mut CUpti_RangeProfiler_GetCounterDataInfo_Params,
        ) -> CUptiResult,
        ::libloading::Error,
    >,
    pub cuptiRangeProfilerCounterDataGetRangeInfo: Result<
        unsafe extern "C" fn(
            pParams: *mut CUpti_RangeProfiler_CounterData_GetRangeInfo_Params,
        ) -> CUptiResult,
        ::libloading::Error,
    >,
    pub cuptiRangeProfilerGetDevicePartitionInfo: Result<
        unsafe extern "C" fn(
            pParams: *mut CUpti_RangeProfiler_GetDevicePartitionInfo_Params,
        ) -> CUptiResult,
        ::libloading::Error,
    >,
    pub cuptiSassMetricsGetNumOfMetrics: Result<
        unsafe extern "C" fn(pParams: *mut CUpti_SassMetrics_GetNumOfMetrics_Params) -> CUptiResult,
        ::libloading::Error,
    >,
    pub cuptiSassMetricsGetMetrics: Result<
        unsafe extern "C" fn(pParams: *mut CUpti_SassMetrics_GetMetrics_Params) -> CUptiResult,
        ::libloading::Error,
    >,
    pub cuptiSassMetricsGetProperties: Result<
        unsafe extern "C" fn(pParams: *mut CUpti_SassMetrics_GetProperties_Params) -> CUptiResult,
        ::libloading::Error,
    >,
    pub cuptiSassMetricsSetConfig: Result<
        unsafe extern "C" fn(pParams: *mut CUpti_SassMetricsSetConfig_Params) -> CUptiResult,
        ::libloading::Error,
    >,
    pub cuptiSassMetricsUnsetConfig: Result<
        unsafe extern "C" fn(pParams: *mut CUpti_SassMetricsUnsetConfig_Params) -> CUptiResult,
        ::libloading::Error,
    >,
    pub cuptiSassMetricsEnable: Result<
        unsafe extern "C" fn(pParams: *mut CUpti_SassMetricsEnable_Params) -> CUptiResult,
        ::libloading::Error,
    >,
    pub cuptiSassMetricsDisable: Result<
        unsafe extern "C" fn(pParams: *mut CUpti_SassMetricsDisable_Params) -> CUptiResult,
        ::libloading::Error,
    >,
    pub cuptiSassMetricsGetDataProperties: Result<
        unsafe extern "C" fn(
            pParams: *mut CUpti_SassMetricsGetDataProperties_Params,
        ) -> CUptiResult,
        ::libloading::Error,
    >,
    pub cuptiSassMetricsFlushData: Result<
        unsafe extern "C" fn(pParams: *mut CUpti_SassMetricsFlushData_Params) -> CUptiResult,
        ::libloading::Error,
    >,
    pub cuptiCheckpointSave: Result<
        unsafe extern "C" fn(handle: *mut CUpti_Checkpoint) -> CUptiResult,
        ::libloading::Error,
    >,
    pub cuptiCheckpointRestore: Result<
        unsafe extern "C" fn(handle: *mut CUpti_Checkpoint) -> CUptiResult,
        ::libloading::Error,
    >,
    pub cuptiCheckpointFree: Result<
        unsafe extern "C" fn(handle: *mut CUpti_Checkpoint) -> CUptiResult,
        ::libloading::Error,
    >,
    pub cuptiDeviceGetChipName: Result<
        unsafe extern "C" fn(pParams: *mut CUpti_Device_GetChipName_Params) -> CUptiResult,
        ::libloading::Error,
    >,
}
impl CuptiLib {
    pub unsafe fn new<P>(path: P) -> Result<Self, ::libloading::Error>
    where
        P: AsRef<::std::ffi::OsStr>,
    {
        let library = ::libloading::Library::new(path)?;
        Self::from_library(library)
    }
    pub unsafe fn from_library<L>(library: L) -> Result<Self, ::libloading::Error>
    where
        L: Into<::libloading::Library>,
    {
        let __library = library.into();
        let cuptiGetResultString = __library.get(b"cuptiGetResultString\0").map(|sym| *sym);
        let cuptiGetErrorMessage = __library.get(b"cuptiGetErrorMessage\0").map(|sym| *sym);
        let cuptiGetVersion = __library.get(b"cuptiGetVersion\0").map(|sym| *sym);
        let cuptiSupportedDomains = __library.get(b"cuptiSupportedDomains\0").map(|sym| *sym);
        let cuptiSubscribe = __library.get(b"cuptiSubscribe\0").map(|sym| *sym);
        let cuptiSubscribe_v2 = __library.get(b"cuptiSubscribe_v2\0").map(|sym| *sym);
        let cuptiUnsubscribe = __library.get(b"cuptiUnsubscribe\0").map(|sym| *sym);
        let cuptiGetCallbackState = __library.get(b"cuptiGetCallbackState\0").map(|sym| *sym);
        let cuptiGetEnabledCallbacks = __library.get(b"cuptiGetEnabledCallbacks\0").map(|sym| *sym);
        let cuptiEnableCallback = __library.get(b"cuptiEnableCallback\0").map(|sym| *sym);
        let cuptiEnableDomain = __library.get(b"cuptiEnableDomain\0").map(|sym| *sym);
        let cuptiEnableAllDomains = __library.get(b"cuptiEnableAllDomains\0").map(|sym| *sym);
        let cuptiGetCallbackName = __library.get(b"cuptiGetCallbackName\0").map(|sym| *sym);
        let cuptiSetEventCollectionMode = __library
            .get(b"cuptiSetEventCollectionMode\0")
            .map(|sym| *sym);
        let cuptiDeviceGetAttribute = __library.get(b"cuptiDeviceGetAttribute\0").map(|sym| *sym);
        let cuptiDeviceGetNumEventDomains = __library
            .get(b"cuptiDeviceGetNumEventDomains\0")
            .map(|sym| *sym);
        let cuptiDeviceEnumEventDomains = __library
            .get(b"cuptiDeviceEnumEventDomains\0")
            .map(|sym| *sym);
        let cuptiDeviceGetEventDomainAttribute = __library
            .get(b"cuptiDeviceGetEventDomainAttribute\0")
            .map(|sym| *sym);
        let cuptiGetNumEventDomains = __library.get(b"cuptiGetNumEventDomains\0").map(|sym| *sym);
        let cuptiEnumEventDomains = __library.get(b"cuptiEnumEventDomains\0").map(|sym| *sym);
        let cuptiEventDomainGetAttribute = __library
            .get(b"cuptiEventDomainGetAttribute\0")
            .map(|sym| *sym);
        let cuptiEventDomainGetNumEvents = __library
            .get(b"cuptiEventDomainGetNumEvents\0")
            .map(|sym| *sym);
        let cuptiEventDomainEnumEvents = __library
            .get(b"cuptiEventDomainEnumEvents\0")
            .map(|sym| *sym);
        let cuptiEventGetAttribute = __library.get(b"cuptiEventGetAttribute\0").map(|sym| *sym);
        let cuptiEventGetIdFromName = __library.get(b"cuptiEventGetIdFromName\0").map(|sym| *sym);
        let cuptiEventGroupCreate = __library.get(b"cuptiEventGroupCreate\0").map(|sym| *sym);
        let cuptiEventGroupDestroy = __library.get(b"cuptiEventGroupDestroy\0").map(|sym| *sym);
        let cuptiEventGroupGetAttribute = __library
            .get(b"cuptiEventGroupGetAttribute\0")
            .map(|sym| *sym);
        let cuptiEventGroupSetAttribute = __library
            .get(b"cuptiEventGroupSetAttribute\0")
            .map(|sym| *sym);
        let cuptiEventGroupAddEvent = __library.get(b"cuptiEventGroupAddEvent\0").map(|sym| *sym);
        let cuptiEventGroupRemoveEvent = __library
            .get(b"cuptiEventGroupRemoveEvent\0")
            .map(|sym| *sym);
        let cuptiEventGroupRemoveAllEvents = __library
            .get(b"cuptiEventGroupRemoveAllEvents\0")
            .map(|sym| *sym);
        let cuptiEventGroupResetAllEvents = __library
            .get(b"cuptiEventGroupResetAllEvents\0")
            .map(|sym| *sym);
        let cuptiEventGroupEnable = __library.get(b"cuptiEventGroupEnable\0").map(|sym| *sym);
        let cuptiEventGroupDisable = __library.get(b"cuptiEventGroupDisable\0").map(|sym| *sym);
        let cuptiEventGroupReadEvent = __library.get(b"cuptiEventGroupReadEvent\0").map(|sym| *sym);
        let cuptiEventGroupReadAllEvents = __library
            .get(b"cuptiEventGroupReadAllEvents\0")
            .map(|sym| *sym);
        let cuptiEventGroupSetsCreate = __library
            .get(b"cuptiEventGroupSetsCreate\0")
            .map(|sym| *sym);
        let cuptiEventGroupSetsDestroy = __library
            .get(b"cuptiEventGroupSetsDestroy\0")
            .map(|sym| *sym);
        let cuptiEventGroupSetEnable = __library.get(b"cuptiEventGroupSetEnable\0").map(|sym| *sym);
        let cuptiEventGroupSetDisable = __library
            .get(b"cuptiEventGroupSetDisable\0")
            .map(|sym| *sym);
        let cuptiEnableKernelReplayMode = __library
            .get(b"cuptiEnableKernelReplayMode\0")
            .map(|sym| *sym);
        let cuptiDisableKernelReplayMode = __library
            .get(b"cuptiDisableKernelReplayMode\0")
            .map(|sym| *sym);
        let cuptiKernelReplaySubscribeUpdate = __library
            .get(b"cuptiKernelReplaySubscribeUpdate\0")
            .map(|sym| *sym);
        let cuptiGetNumMetrics = __library.get(b"cuptiGetNumMetrics\0").map(|sym| *sym);
        let cuptiEnumMetrics = __library.get(b"cuptiEnumMetrics\0").map(|sym| *sym);
        let cuptiDeviceGetNumMetrics = __library.get(b"cuptiDeviceGetNumMetrics\0").map(|sym| *sym);
        let cuptiDeviceEnumMetrics = __library.get(b"cuptiDeviceEnumMetrics\0").map(|sym| *sym);
        let cuptiMetricGetAttribute = __library.get(b"cuptiMetricGetAttribute\0").map(|sym| *sym);
        let cuptiMetricGetIdFromName = __library.get(b"cuptiMetricGetIdFromName\0").map(|sym| *sym);
        let cuptiMetricGetNumEvents = __library.get(b"cuptiMetricGetNumEvents\0").map(|sym| *sym);
        let cuptiMetricEnumEvents = __library.get(b"cuptiMetricEnumEvents\0").map(|sym| *sym);
        let cuptiMetricGetNumProperties = __library
            .get(b"cuptiMetricGetNumProperties\0")
            .map(|sym| *sym);
        let cuptiMetricEnumProperties = __library
            .get(b"cuptiMetricEnumProperties\0")
            .map(|sym| *sym);
        let cuptiMetricGetRequiredEventGroupSets = __library
            .get(b"cuptiMetricGetRequiredEventGroupSets\0")
            .map(|sym| *sym);
        let cuptiMetricCreateEventGroupSets = __library
            .get(b"cuptiMetricCreateEventGroupSets\0")
            .map(|sym| *sym);
        let cuptiMetricGetValue = __library.get(b"cuptiMetricGetValue\0").map(|sym| *sym);
        let cuptiMetricGetValue2 = __library.get(b"cuptiMetricGetValue2\0").map(|sym| *sym);
        let cuptiGetTimestamp = __library.get(b"cuptiGetTimestamp\0").map(|sym| *sym);
        let cuptiGetTimestamp_v2 = __library.get(b"cuptiGetTimestamp_v2\0").map(|sym| *sym);
        let cuptiGetContextId = __library.get(b"cuptiGetContextId\0").map(|sym| *sym);
        let cuptiGetStreamId = __library.get(b"cuptiGetStreamId\0").map(|sym| *sym);
        let cuptiGetStreamIdEx = __library.get(b"cuptiGetStreamIdEx\0").map(|sym| *sym);
        let cuptiGetDeviceId = __library.get(b"cuptiGetDeviceId\0").map(|sym| *sym);
        let cuptiGetGraphNodeId = __library.get(b"cuptiGetGraphNodeId\0").map(|sym| *sym);
        let cuptiGetGraphId = __library.get(b"cuptiGetGraphId\0").map(|sym| *sym);
        let cuptiGetGraphExecId = __library.get(b"cuptiGetGraphExecId\0").map(|sym| *sym);
        let cuptiGetCudaEventId = __library.get(b"cuptiGetCudaEventId\0").map(|sym| *sym);
        let cuptiActivityEnable = __library.get(b"cuptiActivityEnable\0").map(|sym| *sym);
        let cuptiActivityEnableAndDump = __library
            .get(b"cuptiActivityEnableAndDump\0")
            .map(|sym| *sym);
        let cuptiActivityDisable = __library.get(b"cuptiActivityDisable\0").map(|sym| *sym);
        let cuptiActivityEnable_v2 = __library.get(b"cuptiActivityEnable_v2\0").map(|sym| *sym);
        let cuptiActivityDisable_v2 = __library.get(b"cuptiActivityDisable_v2\0").map(|sym| *sym);
        let cuptiActivityEnableAndDump_v2 = __library
            .get(b"cuptiActivityEnableAndDump_v2\0")
            .map(|sym| *sym);
        let cuptiActivityGetEnabledKinds = __library
            .get(b"cuptiActivityGetEnabledKinds\0")
            .map(|sym| *sym);
        let cuptiActivityGetStructSize = __library
            .get(b"cuptiActivityGetStructSize\0")
            .map(|sym| *sym);
        let cuptiIsTracingSessionRunning = __library
            .get(b"cuptiIsTracingSessionRunning\0")
            .map(|sym| *sym);
        let cuptiActivityEnableContext = __library
            .get(b"cuptiActivityEnableContext\0")
            .map(|sym| *sym);
        let cuptiActivityDisableContext = __library
            .get(b"cuptiActivityDisableContext\0")
            .map(|sym| *sym);
        let cuptiActivityGetNumDroppedRecords = __library
            .get(b"cuptiActivityGetNumDroppedRecords\0")
            .map(|sym| *sym);
        let cuptiActivityGetNumDroppedRecords_v2 = __library
            .get(b"cuptiActivityGetNumDroppedRecords_v2\0")
            .map(|sym| *sym);
        let cuptiActivityGetNextRecord = __library
            .get(b"cuptiActivityGetNextRecord\0")
            .map(|sym| *sym);
        let cuptiActivityGetNextRecord_v2 = __library
            .get(b"cuptiActivityGetNextRecord_v2\0")
            .map(|sym| *sym);
        let cuptiActivityRegisterCallbacks = __library
            .get(b"cuptiActivityRegisterCallbacks\0")
            .map(|sym| *sym);
        let cuptiActivityRegisterCallbacks_v2 = __library
            .get(b"cuptiActivityRegisterCallbacks_v2\0")
            .map(|sym| *sym);
        let cuptiActivityFlush = __library.get(b"cuptiActivityFlush\0").map(|sym| *sym);
        let cuptiActivityFlushAll = __library.get(b"cuptiActivityFlushAll\0").map(|sym| *sym);
        let cuptiActivityGetAttribute = __library
            .get(b"cuptiActivityGetAttribute\0")
            .map(|sym| *sym);
        let cuptiActivityGetAttribute_v2 = __library
            .get(b"cuptiActivityGetAttribute_v2\0")
            .map(|sym| *sym);
        let cuptiActivitySetAttribute = __library
            .get(b"cuptiActivitySetAttribute\0")
            .map(|sym| *sym);
        let cuptiActivitySetAttribute_v2 = __library
            .get(b"cuptiActivitySetAttribute_v2\0")
            .map(|sym| *sym);
        let cuptiActivityConfigureUnifiedMemoryCounter = __library
            .get(b"cuptiActivityConfigureUnifiedMemoryCounter\0")
            .map(|sym| *sym);
        let cuptiGetAutoBoostState = __library.get(b"cuptiGetAutoBoostState\0").map(|sym| *sym);
        let cuptiActivityConfigurePCSampling = __library
            .get(b"cuptiActivityConfigurePCSampling\0")
            .map(|sym| *sym);
        let cuptiGetLastError = __library.get(b"cuptiGetLastError\0").map(|sym| *sym);
        let cuptiSetThreadIdType = __library.get(b"cuptiSetThreadIdType\0").map(|sym| *sym);
        let cuptiGetThreadIdType = __library.get(b"cuptiGetThreadIdType\0").map(|sym| *sym);
        let cuptiComputeCapabilitySupported = __library
            .get(b"cuptiComputeCapabilitySupported\0")
            .map(|sym| *sym);
        let cuptiDeviceSupported = __library.get(b"cuptiDeviceSupported\0").map(|sym| *sym);
        let cuptiDeviceVirtualizationMode = __library
            .get(b"cuptiDeviceVirtualizationMode\0")
            .map(|sym| *sym);
        let cuptiFinalize = __library.get(b"cuptiFinalize\0").map(|sym| *sym);
        let cuptiActivityPushExternalCorrelationId = __library
            .get(b"cuptiActivityPushExternalCorrelationId\0")
            .map(|sym| *sym);
        let cuptiActivityPopExternalCorrelationId = __library
            .get(b"cuptiActivityPopExternalCorrelationId\0")
            .map(|sym| *sym);
        let cuptiActivityPushExternalCorrelationId_v2 = __library
            .get(b"cuptiActivityPushExternalCorrelationId_v2\0")
            .map(|sym| *sym);
        let cuptiActivityPopExternalCorrelationId_v2 = __library
            .get(b"cuptiActivityPopExternalCorrelationId_v2\0")
            .map(|sym| *sym);
        let cuptiActivityEnableLatencyTimestamps = __library
            .get(b"cuptiActivityEnableLatencyTimestamps\0")
            .map(|sym| *sym);
        let cuptiActivityFlushPeriod = __library.get(b"cuptiActivityFlushPeriod\0").map(|sym| *sym);
        let cuptiActivityEnableLaunchAttributes = __library
            .get(b"cuptiActivityEnableLaunchAttributes\0")
            .map(|sym| *sym);
        let cuptiActivityRegisterTimestampCallback = __library
            .get(b"cuptiActivityRegisterTimestampCallback\0")
            .map(|sym| *sym);
        let cuptiActivityEnableDeviceGraph = __library
            .get(b"cuptiActivityEnableDeviceGraph\0")
            .map(|sym| *sym);
        let cuptiActivityEnableDriverApi = __library
            .get(b"cuptiActivityEnableDriverApi\0")
            .map(|sym| *sym);
        let cuptiActivityEnableDriverApi_v2 = __library
            .get(b"cuptiActivityEnableDriverApi_v2\0")
            .map(|sym| *sym);
        let cuptiActivityEnableRuntimeApi = __library
            .get(b"cuptiActivityEnableRuntimeApi\0")
            .map(|sym| *sym);
        let cuptiActivityEnableRuntimeApi_v2 = __library
            .get(b"cuptiActivityEnableRuntimeApi_v2\0")
            .map(|sym| *sym);
        let cuptiActivityEnableHWTrace = __library
            .get(b"cuptiActivityEnableHWTrace\0")
            .map(|sym| *sym);
        let cuptiActivityEnableAllSyncRecords = __library
            .get(b"cuptiActivityEnableAllSyncRecords\0")
            .map(|sym| *sym);
        let cuptiActivityEnableCudaEventDeviceTimestamps = __library
            .get(b"cuptiActivityEnableCudaEventDeviceTimestamps\0")
            .map(|sym| *sym);
        let cuptiPCSamplingSetConfigurationAttribute = __library
            .get(b"cuptiPCSamplingSetConfigurationAttribute\0")
            .map(|sym| *sym);
        let cuptiPCSamplingGetConfigurationAttribute = __library
            .get(b"cuptiPCSamplingGetConfigurationAttribute\0")
            .map(|sym| *sym);
        let cuptiPCSamplingGetData = __library.get(b"cuptiPCSamplingGetData\0").map(|sym| *sym);
        let cuptiPCSamplingEnable = __library.get(b"cuptiPCSamplingEnable\0").map(|sym| *sym);
        let cuptiPCSamplingDisable = __library.get(b"cuptiPCSamplingDisable\0").map(|sym| *sym);
        let cuptiPCSamplingStart = __library.get(b"cuptiPCSamplingStart\0").map(|sym| *sym);
        let cuptiPCSamplingStop = __library.get(b"cuptiPCSamplingStop\0").map(|sym| *sym);
        let cuptiPCSamplingGetNumStallReasons = __library
            .get(b"cuptiPCSamplingGetNumStallReasons\0")
            .map(|sym| *sym);
        let cuptiPCSamplingGetStallReasons = __library
            .get(b"cuptiPCSamplingGetStallReasons\0")
            .map(|sym| *sym);
        let cuptiGetSassToSourceCorrelation = __library
            .get(b"cuptiGetSassToSourceCorrelation\0")
            .map(|sym| *sym);
        let cuptiGetCubinCrc = __library.get(b"cuptiGetCubinCrc\0").map(|sym| *sym);
        let cuptiRegisterComputeCrcCallback = __library
            .get(b"cuptiRegisterComputeCrcCallback\0")
            .map(|sym| *sym);
        let cuptiPmSamplingSetConfig = __library.get(b"cuptiPmSamplingSetConfig\0").map(|sym| *sym);
        let cuptiPmSamplingEnable = __library.get(b"cuptiPmSamplingEnable\0").map(|sym| *sym);
        let cuptiPmSamplingDisable = __library.get(b"cuptiPmSamplingDisable\0").map(|sym| *sym);
        let cuptiPmSamplingStart = __library.get(b"cuptiPmSamplingStart\0").map(|sym| *sym);
        let cuptiPmSamplingStop = __library.get(b"cuptiPmSamplingStop\0").map(|sym| *sym);
        let cuptiPmSamplingDecodeData = __library
            .get(b"cuptiPmSamplingDecodeData\0")
            .map(|sym| *sym);
        let cuptiPmSamplingGetCounterAvailability = __library
            .get(b"cuptiPmSamplingGetCounterAvailability\0")
            .map(|sym| *sym);
        let cuptiPmSamplingGetCounterDataSize = __library
            .get(b"cuptiPmSamplingGetCounterDataSize\0")
            .map(|sym| *sym);
        let cuptiPmSamplingCounterDataImageInitialize = __library
            .get(b"cuptiPmSamplingCounterDataImageInitialize\0")
            .map(|sym| *sym);
        let cuptiPmSamplingGetCounterDataInfo = __library
            .get(b"cuptiPmSamplingGetCounterDataInfo\0")
            .map(|sym| *sym);
        let cuptiPmSamplingCounterDataGetSampleInfo = __library
            .get(b"cuptiPmSamplingCounterDataGetSampleInfo\0")
            .map(|sym| *sym);
        let cuptiProfilerInitialize = __library.get(b"cuptiProfilerInitialize\0").map(|sym| *sym);
        let cuptiProfilerDeInitialize = __library
            .get(b"cuptiProfilerDeInitialize\0")
            .map(|sym| *sym);
        let cuptiProfilerCounterDataImageCalculateSize = __library
            .get(b"cuptiProfilerCounterDataImageCalculateSize\0")
            .map(|sym| *sym);
        let cuptiProfilerCounterDataImageInitialize = __library
            .get(b"cuptiProfilerCounterDataImageInitialize\0")
            .map(|sym| *sym);
        let cuptiProfilerCounterDataImageCalculateScratchBufferSize = __library
            .get(b"cuptiProfilerCounterDataImageCalculateScratchBufferSize\0")
            .map(|sym| *sym);
        let cuptiProfilerCounterDataImageInitializeScratchBuffer = __library
            .get(b"cuptiProfilerCounterDataImageInitializeScratchBuffer\0")
            .map(|sym| *sym);
        let cuptiProfilerBeginSession = __library
            .get(b"cuptiProfilerBeginSession\0")
            .map(|sym| *sym);
        let cuptiProfilerEndSession = __library.get(b"cuptiProfilerEndSession\0").map(|sym| *sym);
        let cuptiProfilerSetConfig = __library.get(b"cuptiProfilerSetConfig\0").map(|sym| *sym);
        let cuptiProfilerUnsetConfig = __library.get(b"cuptiProfilerUnsetConfig\0").map(|sym| *sym);
        let cuptiProfilerBeginPass = __library.get(b"cuptiProfilerBeginPass\0").map(|sym| *sym);
        let cuptiProfilerEndPass = __library.get(b"cuptiProfilerEndPass\0").map(|sym| *sym);
        let cuptiProfilerEnableProfiling = __library
            .get(b"cuptiProfilerEnableProfiling\0")
            .map(|sym| *sym);
        let cuptiProfilerDisableProfiling = __library
            .get(b"cuptiProfilerDisableProfiling\0")
            .map(|sym| *sym);
        let cuptiProfilerIsPassCollected = __library
            .get(b"cuptiProfilerIsPassCollected\0")
            .map(|sym| *sym);
        let cuptiProfilerFlushCounterData = __library
            .get(b"cuptiProfilerFlushCounterData\0")
            .map(|sym| *sym);
        let cuptiProfilerPushRange = __library.get(b"cuptiProfilerPushRange\0").map(|sym| *sym);
        let cuptiProfilerPopRange = __library.get(b"cuptiProfilerPopRange\0").map(|sym| *sym);
        let cuptiProfilerGetCounterAvailability = __library
            .get(b"cuptiProfilerGetCounterAvailability\0")
            .map(|sym| *sym);
        let cuptiProfilerDeviceSupported = __library
            .get(b"cuptiProfilerDeviceSupported\0")
            .map(|sym| *sym);
        let cuptiClockControlGetStatus = __library
            .get(b"cuptiClockControlGetStatus\0")
            .map(|sym| *sym);
        let cuptiClockControlLock = __library.get(b"cuptiClockControlLock\0").map(|sym| *sym);
        let cuptiClockControlUnlock = __library.get(b"cuptiClockControlUnlock\0").map(|sym| *sym);
        let cuptiProfilerHostInitialize = __library
            .get(b"cuptiProfilerHostInitialize\0")
            .map(|sym| *sym);
        let cuptiProfilerHostDeinitialize = __library
            .get(b"cuptiProfilerHostDeinitialize\0")
            .map(|sym| *sym);
        let cuptiProfilerHostGetSupportedChips = __library
            .get(b"cuptiProfilerHostGetSupportedChips\0")
            .map(|sym| *sym);
        let cuptiProfilerHostGetBaseMetrics = __library
            .get(b"cuptiProfilerHostGetBaseMetrics\0")
            .map(|sym| *sym);
        let cuptiProfilerHostGetSubMetrics = __library
            .get(b"cuptiProfilerHostGetSubMetrics\0")
            .map(|sym| *sym);
        let cuptiProfilerHostGetMetricProperties = __library
            .get(b"cuptiProfilerHostGetMetricProperties\0")
            .map(|sym| *sym);
        let cuptiProfilerHostGetRangeName = __library
            .get(b"cuptiProfilerHostGetRangeName\0")
            .map(|sym| *sym);
        let cuptiProfilerHostEvaluateToGpuValues = __library
            .get(b"cuptiProfilerHostEvaluateToGpuValues\0")
            .map(|sym| *sym);
        let cuptiProfilerHostConfigAddMetrics = __library
            .get(b"cuptiProfilerHostConfigAddMetrics\0")
            .map(|sym| *sym);
        let cuptiProfilerHostGetConfigImageSize = __library
            .get(b"cuptiProfilerHostGetConfigImageSize\0")
            .map(|sym| *sym);
        let cuptiProfilerHostGetConfigImage = __library
            .get(b"cuptiProfilerHostGetConfigImage\0")
            .map(|sym| *sym);
        let cuptiProfilerHostGetNumOfPasses = __library
            .get(b"cuptiProfilerHostGetNumOfPasses\0")
            .map(|sym| *sym);
        let cuptiProfilerHostGetMaxNumHardwareMetricsPerPass = __library
            .get(b"cuptiProfilerHostGetMaxNumHardwareMetricsPerPass\0")
            .map(|sym| *sym);
        let cuptiProfilerHostGetSinglePassSets = __library
            .get(b"cuptiProfilerHostGetSinglePassSets\0")
            .map(|sym| *sym);
        let cuptiProfilerHostGetMetricsInSinglePassSet = __library
            .get(b"cuptiProfilerHostGetMetricsInSinglePassSet\0")
            .map(|sym| *sym);
        let cuptiProfilerHostSetDevicePartitionInfo = __library
            .get(b"cuptiProfilerHostSetDevicePartitionInfo\0")
            .map(|sym| *sym);
        let cuptiRangeProfilerSetConfig = __library
            .get(b"cuptiRangeProfilerSetConfig\0")
            .map(|sym| *sym);
        let cuptiRangeProfilerEnable = __library.get(b"cuptiRangeProfilerEnable\0").map(|sym| *sym);
        let cuptiRangeProfilerDisable = __library
            .get(b"cuptiRangeProfilerDisable\0")
            .map(|sym| *sym);
        let cuptiRangeProfilerStart = __library.get(b"cuptiRangeProfilerStart\0").map(|sym| *sym);
        let cuptiRangeProfilerStop = __library.get(b"cuptiRangeProfilerStop\0").map(|sym| *sym);
        let cuptiRangeProfilerPushRange = __library
            .get(b"cuptiRangeProfilerPushRange\0")
            .map(|sym| *sym);
        let cuptiRangeProfilerPopRange = __library
            .get(b"cuptiRangeProfilerPopRange\0")
            .map(|sym| *sym);
        let cuptiRangeProfilerDecodeData = __library
            .get(b"cuptiRangeProfilerDecodeData\0")
            .map(|sym| *sym);
        let cuptiRangeProfilerGetCounterDataSize = __library
            .get(b"cuptiRangeProfilerGetCounterDataSize\0")
            .map(|sym| *sym);
        let cuptiRangeProfilerCounterDataImageInitialize = __library
            .get(b"cuptiRangeProfilerCounterDataImageInitialize\0")
            .map(|sym| *sym);
        let cuptiRangeProfilerGetCounterDataInfo = __library
            .get(b"cuptiRangeProfilerGetCounterDataInfo\0")
            .map(|sym| *sym);
        let cuptiRangeProfilerCounterDataGetRangeInfo = __library
            .get(b"cuptiRangeProfilerCounterDataGetRangeInfo\0")
            .map(|sym| *sym);
        let cuptiRangeProfilerGetDevicePartitionInfo = __library
            .get(b"cuptiRangeProfilerGetDevicePartitionInfo\0")
            .map(|sym| *sym);
        let cuptiSassMetricsGetNumOfMetrics = __library
            .get(b"cuptiSassMetricsGetNumOfMetrics\0")
            .map(|sym| *sym);
        let cuptiSassMetricsGetMetrics = __library
            .get(b"cuptiSassMetricsGetMetrics\0")
            .map(|sym| *sym);
        let cuptiSassMetricsGetProperties = __library
            .get(b"cuptiSassMetricsGetProperties\0")
            .map(|sym| *sym);
        let cuptiSassMetricsSetConfig = __library
            .get(b"cuptiSassMetricsSetConfig\0")
            .map(|sym| *sym);
        let cuptiSassMetricsUnsetConfig = __library
            .get(b"cuptiSassMetricsUnsetConfig\0")
            .map(|sym| *sym);
        let cuptiSassMetricsEnable = __library.get(b"cuptiSassMetricsEnable\0").map(|sym| *sym);
        let cuptiSassMetricsDisable = __library.get(b"cuptiSassMetricsDisable\0").map(|sym| *sym);
        let cuptiSassMetricsGetDataProperties = __library
            .get(b"cuptiSassMetricsGetDataProperties\0")
            .map(|sym| *sym);
        let cuptiSassMetricsFlushData = __library
            .get(b"cuptiSassMetricsFlushData\0")
            .map(|sym| *sym);
        let cuptiCheckpointSave = __library.get(b"cuptiCheckpointSave\0").map(|sym| *sym);
        let cuptiCheckpointRestore = __library.get(b"cuptiCheckpointRestore\0").map(|sym| *sym);
        let cuptiCheckpointFree = __library.get(b"cuptiCheckpointFree\0").map(|sym| *sym);
        let cuptiDeviceGetChipName = __library.get(b"cuptiDeviceGetChipName\0").map(|sym| *sym);
        Ok(CuptiLib {
            __library,
            cuptiGetResultString,
            cuptiGetErrorMessage,
            cuptiGetVersion,
            cuptiSupportedDomains,
            cuptiSubscribe,
            cuptiSubscribe_v2,
            cuptiUnsubscribe,
            cuptiGetCallbackState,
            cuptiGetEnabledCallbacks,
            cuptiEnableCallback,
            cuptiEnableDomain,
            cuptiEnableAllDomains,
            cuptiGetCallbackName,
            cuptiSetEventCollectionMode,
            cuptiDeviceGetAttribute,
            cuptiDeviceGetNumEventDomains,
            cuptiDeviceEnumEventDomains,
            cuptiDeviceGetEventDomainAttribute,
            cuptiGetNumEventDomains,
            cuptiEnumEventDomains,
            cuptiEventDomainGetAttribute,
            cuptiEventDomainGetNumEvents,
            cuptiEventDomainEnumEvents,
            cuptiEventGetAttribute,
            cuptiEventGetIdFromName,
            cuptiEventGroupCreate,
            cuptiEventGroupDestroy,
            cuptiEventGroupGetAttribute,
            cuptiEventGroupSetAttribute,
            cuptiEventGroupAddEvent,
            cuptiEventGroupRemoveEvent,
            cuptiEventGroupRemoveAllEvents,
            cuptiEventGroupResetAllEvents,
            cuptiEventGroupEnable,
            cuptiEventGroupDisable,
            cuptiEventGroupReadEvent,
            cuptiEventGroupReadAllEvents,
            cuptiEventGroupSetsCreate,
            cuptiEventGroupSetsDestroy,
            cuptiEventGroupSetEnable,
            cuptiEventGroupSetDisable,
            cuptiEnableKernelReplayMode,
            cuptiDisableKernelReplayMode,
            cuptiKernelReplaySubscribeUpdate,
            cuptiGetNumMetrics,
            cuptiEnumMetrics,
            cuptiDeviceGetNumMetrics,
            cuptiDeviceEnumMetrics,
            cuptiMetricGetAttribute,
            cuptiMetricGetIdFromName,
            cuptiMetricGetNumEvents,
            cuptiMetricEnumEvents,
            cuptiMetricGetNumProperties,
            cuptiMetricEnumProperties,
            cuptiMetricGetRequiredEventGroupSets,
            cuptiMetricCreateEventGroupSets,
            cuptiMetricGetValue,
            cuptiMetricGetValue2,
            cuptiGetTimestamp,
            cuptiGetTimestamp_v2,
            cuptiGetContextId,
            cuptiGetStreamId,
            cuptiGetStreamIdEx,
            cuptiGetDeviceId,
            cuptiGetGraphNodeId,
            cuptiGetGraphId,
            cuptiGetGraphExecId,
            cuptiGetCudaEventId,
            cuptiActivityEnable,
            cuptiActivityEnableAndDump,
            cuptiActivityDisable,
            cuptiActivityEnable_v2,
            cuptiActivityDisable_v2,
            cuptiActivityEnableAndDump_v2,
            cuptiActivityGetEnabledKinds,
            cuptiActivityGetStructSize,
            cuptiIsTracingSessionRunning,
            cuptiActivityEnableContext,
            cuptiActivityDisableContext,
            cuptiActivityGetNumDroppedRecords,
            cuptiActivityGetNumDroppedRecords_v2,
            cuptiActivityGetNextRecord,
            cuptiActivityGetNextRecord_v2,
            cuptiActivityRegisterCallbacks,
            cuptiActivityRegisterCallbacks_v2,
            cuptiActivityFlush,
            cuptiActivityFlushAll,
            cuptiActivityGetAttribute,
            cuptiActivityGetAttribute_v2,
            cuptiActivitySetAttribute,
            cuptiActivitySetAttribute_v2,
            cuptiActivityConfigureUnifiedMemoryCounter,
            cuptiGetAutoBoostState,
            cuptiActivityConfigurePCSampling,
            cuptiGetLastError,
            cuptiSetThreadIdType,
            cuptiGetThreadIdType,
            cuptiComputeCapabilitySupported,
            cuptiDeviceSupported,
            cuptiDeviceVirtualizationMode,
            cuptiFinalize,
            cuptiActivityPushExternalCorrelationId,
            cuptiActivityPopExternalCorrelationId,
            cuptiActivityPushExternalCorrelationId_v2,
            cuptiActivityPopExternalCorrelationId_v2,
            cuptiActivityEnableLatencyTimestamps,
            cuptiActivityFlushPeriod,
            cuptiActivityEnableLaunchAttributes,
            cuptiActivityRegisterTimestampCallback,
            cuptiActivityEnableDeviceGraph,
            cuptiActivityEnableDriverApi,
            cuptiActivityEnableDriverApi_v2,
            cuptiActivityEnableRuntimeApi,
            cuptiActivityEnableRuntimeApi_v2,
            cuptiActivityEnableHWTrace,
            cuptiActivityEnableAllSyncRecords,
            cuptiActivityEnableCudaEventDeviceTimestamps,
            cuptiPCSamplingSetConfigurationAttribute,
            cuptiPCSamplingGetConfigurationAttribute,
            cuptiPCSamplingGetData,
            cuptiPCSamplingEnable,
            cuptiPCSamplingDisable,
            cuptiPCSamplingStart,
            cuptiPCSamplingStop,
            cuptiPCSamplingGetNumStallReasons,
            cuptiPCSamplingGetStallReasons,
            cuptiGetSassToSourceCorrelation,
            cuptiGetCubinCrc,
            cuptiRegisterComputeCrcCallback,
            cuptiPmSamplingSetConfig,
            cuptiPmSamplingEnable,
            cuptiPmSamplingDisable,
            cuptiPmSamplingStart,
            cuptiPmSamplingStop,
            cuptiPmSamplingDecodeData,
            cuptiPmSamplingGetCounterAvailability,
            cuptiPmSamplingGetCounterDataSize,
            cuptiPmSamplingCounterDataImageInitialize,
            cuptiPmSamplingGetCounterDataInfo,
            cuptiPmSamplingCounterDataGetSampleInfo,
            cuptiProfilerInitialize,
            cuptiProfilerDeInitialize,
            cuptiProfilerCounterDataImageCalculateSize,
            cuptiProfilerCounterDataImageInitialize,
            cuptiProfilerCounterDataImageCalculateScratchBufferSize,
            cuptiProfilerCounterDataImageInitializeScratchBuffer,
            cuptiProfilerBeginSession,
            cuptiProfilerEndSession,
            cuptiProfilerSetConfig,
            cuptiProfilerUnsetConfig,
            cuptiProfilerBeginPass,
            cuptiProfilerEndPass,
            cuptiProfilerEnableProfiling,
            cuptiProfilerDisableProfiling,
            cuptiProfilerIsPassCollected,
            cuptiProfilerFlushCounterData,
            cuptiProfilerPushRange,
            cuptiProfilerPopRange,
            cuptiProfilerGetCounterAvailability,
            cuptiProfilerDeviceSupported,
            cuptiClockControlGetStatus,
            cuptiClockControlLock,
            cuptiClockControlUnlock,
            cuptiProfilerHostInitialize,
            cuptiProfilerHostDeinitialize,
            cuptiProfilerHostGetSupportedChips,
            cuptiProfilerHostGetBaseMetrics,
            cuptiProfilerHostGetSubMetrics,
            cuptiProfilerHostGetMetricProperties,
            cuptiProfilerHostGetRangeName,
            cuptiProfilerHostEvaluateToGpuValues,
            cuptiProfilerHostConfigAddMetrics,
            cuptiProfilerHostGetConfigImageSize,
            cuptiProfilerHostGetConfigImage,
            cuptiProfilerHostGetNumOfPasses,
            cuptiProfilerHostGetMaxNumHardwareMetricsPerPass,
            cuptiProfilerHostGetSinglePassSets,
            cuptiProfilerHostGetMetricsInSinglePassSet,
            cuptiProfilerHostSetDevicePartitionInfo,
            cuptiRangeProfilerSetConfig,
            cuptiRangeProfilerEnable,
            cuptiRangeProfilerDisable,
            cuptiRangeProfilerStart,
            cuptiRangeProfilerStop,
            cuptiRangeProfilerPushRange,
            cuptiRangeProfilerPopRange,
            cuptiRangeProfilerDecodeData,
            cuptiRangeProfilerGetCounterDataSize,
            cuptiRangeProfilerCounterDataImageInitialize,
            cuptiRangeProfilerGetCounterDataInfo,
            cuptiRangeProfilerCounterDataGetRangeInfo,
            cuptiRangeProfilerGetDevicePartitionInfo,
            cuptiSassMetricsGetNumOfMetrics,
            cuptiSassMetricsGetMetrics,
            cuptiSassMetricsGetProperties,
            cuptiSassMetricsSetConfig,
            cuptiSassMetricsUnsetConfig,
            cuptiSassMetricsEnable,
            cuptiSassMetricsDisable,
            cuptiSassMetricsGetDataProperties,
            cuptiSassMetricsFlushData,
            cuptiCheckpointSave,
            cuptiCheckpointRestore,
            cuptiCheckpointFree,
            cuptiDeviceGetChipName,
        })
    }
    pub unsafe fn cuptiGetResultString(
        &self,
        result: CUptiResult,
        str_: *mut *const ::std::os::raw::c_char,
    ) -> CUptiResult {
        (self
            .cuptiGetResultString
            .as_ref()
            .expect("Expected function, got error."))(result, str_)
    }
    pub unsafe fn cuptiGetErrorMessage(
        &self,
        result: CUptiResult,
        str_: *mut *const ::std::os::raw::c_char,
    ) -> CUptiResult {
        (self
            .cuptiGetErrorMessage
            .as_ref()
            .expect("Expected function, got error."))(result, str_)
    }
    pub unsafe fn cuptiGetVersion(&self, version: *mut u32) -> CUptiResult {
        (self
            .cuptiGetVersion
            .as_ref()
            .expect("Expected function, got error."))(version)
    }
    pub unsafe fn cuptiSupportedDomains(
        &self,
        domainCount: *mut usize,
        domainTable: *mut CUpti_DomainTable,
    ) -> CUptiResult {
        (self
            .cuptiSupportedDomains
            .as_ref()
            .expect("Expected function, got error."))(domainCount, domainTable)
    }
    pub unsafe fn cuptiSubscribe(
        &self,
        subscriber: *mut CUpti_SubscriberHandle,
        callback: CUpti_CallbackFunc,
        userdata: *mut ::std::os::raw::c_void,
    ) -> CUptiResult {
        (self
            .cuptiSubscribe
            .as_ref()
            .expect("Expected function, got error."))(subscriber, callback, userdata)
    }
    pub unsafe fn cuptiSubscribe_v2(
        &self,
        subscriber: *mut CUpti_SubscriberHandle,
        callback: CUpti_CallbackFunc,
        userdata: *mut ::std::os::raw::c_void,
        pParams: *mut CUpti_SubscriberParams,
    ) -> CUptiResult {
        (self
            .cuptiSubscribe_v2
            .as_ref()
            .expect("Expected function, got error."))(
            subscriber, callback, userdata, pParams
        )
    }
    pub unsafe fn cuptiUnsubscribe(&self, subscriber: CUpti_SubscriberHandle) -> CUptiResult {
        (self
            .cuptiUnsubscribe
            .as_ref()
            .expect("Expected function, got error."))(subscriber)
    }
    pub unsafe fn cuptiGetCallbackState(
        &self,
        enable: *mut u32,
        subscriber: CUpti_SubscriberHandle,
        domain: CUpti_CallbackDomain,
        cbid: CUpti_CallbackId,
    ) -> CUptiResult {
        (self
            .cuptiGetCallbackState
            .as_ref()
            .expect("Expected function, got error."))(enable, subscriber, domain, cbid)
    }
    pub unsafe fn cuptiGetEnabledCallbacks(
        &self,
        subscriber: CUpti_SubscriberHandle,
        domain: CUpti_CallbackDomain,
        buffer: *mut CUpti_CallbackId,
        bufferSize: *mut u32,
        enabledCallbacksCount: *mut u32,
    ) -> CUptiResult {
        (self
            .cuptiGetEnabledCallbacks
            .as_ref()
            .expect("Expected function, got error."))(
            subscriber,
            domain,
            buffer,
            bufferSize,
            enabledCallbacksCount,
        )
    }
    pub unsafe fn cuptiEnableCallback(
        &self,
        enable: u32,
        subscriber: CUpti_SubscriberHandle,
        domain: CUpti_CallbackDomain,
        cbid: CUpti_CallbackId,
    ) -> CUptiResult {
        (self
            .cuptiEnableCallback
            .as_ref()
            .expect("Expected function, got error."))(enable, subscriber, domain, cbid)
    }
    pub unsafe fn cuptiEnableDomain(
        &self,
        enable: u32,
        subscriber: CUpti_SubscriberHandle,
        domain: CUpti_CallbackDomain,
    ) -> CUptiResult {
        (self
            .cuptiEnableDomain
            .as_ref()
            .expect("Expected function, got error."))(enable, subscriber, domain)
    }
    pub unsafe fn cuptiEnableAllDomains(
        &self,
        enable: u32,
        subscriber: CUpti_SubscriberHandle,
    ) -> CUptiResult {
        (self
            .cuptiEnableAllDomains
            .as_ref()
            .expect("Expected function, got error."))(enable, subscriber)
    }
    pub unsafe fn cuptiGetCallbackName(
        &self,
        domain: CUpti_CallbackDomain,
        cbid: u32,
        name: *mut *const ::std::os::raw::c_char,
    ) -> CUptiResult {
        (self
            .cuptiGetCallbackName
            .as_ref()
            .expect("Expected function, got error."))(domain, cbid, name)
    }
    pub unsafe fn cuptiSetEventCollectionMode(
        &self,
        context: CUcontext,
        mode: CUpti_EventCollectionMode,
    ) -> CUptiResult {
        (self
            .cuptiSetEventCollectionMode
            .as_ref()
            .expect("Expected function, got error."))(context, mode)
    }
    pub unsafe fn cuptiDeviceGetAttribute(
        &self,
        device: CUdevice,
        attrib: CUpti_DeviceAttribute,
        valueSize: *mut usize,
        value: *mut ::std::os::raw::c_void,
    ) -> CUptiResult {
        (self
            .cuptiDeviceGetAttribute
            .as_ref()
            .expect("Expected function, got error."))(device, attrib, valueSize, value)
    }
    pub unsafe fn cuptiDeviceGetNumEventDomains(
        &self,
        device: CUdevice,
        numDomains: *mut u32,
    ) -> CUptiResult {
        (self
            .cuptiDeviceGetNumEventDomains
            .as_ref()
            .expect("Expected function, got error."))(device, numDomains)
    }
    pub unsafe fn cuptiDeviceEnumEventDomains(
        &self,
        device: CUdevice,
        arraySizeBytes: *mut usize,
        domainArray: *mut CUpti_EventDomainID,
    ) -> CUptiResult {
        (self
            .cuptiDeviceEnumEventDomains
            .as_ref()
            .expect("Expected function, got error."))(device, arraySizeBytes, domainArray)
    }
    pub unsafe fn cuptiDeviceGetEventDomainAttribute(
        &self,
        device: CUdevice,
        eventDomain: CUpti_EventDomainID,
        attrib: CUpti_EventDomainAttribute,
        valueSize: *mut usize,
        value: *mut ::std::os::raw::c_void,
    ) -> CUptiResult {
        (self
            .cuptiDeviceGetEventDomainAttribute
            .as_ref()
            .expect("Expected function, got error."))(
            device, eventDomain, attrib, valueSize, value
        )
    }
    pub unsafe fn cuptiGetNumEventDomains(&self, numDomains: *mut u32) -> CUptiResult {
        (self
            .cuptiGetNumEventDomains
            .as_ref()
            .expect("Expected function, got error."))(numDomains)
    }
    pub unsafe fn cuptiEnumEventDomains(
        &self,
        arraySizeBytes: *mut usize,
        domainArray: *mut CUpti_EventDomainID,
    ) -> CUptiResult {
        (self
            .cuptiEnumEventDomains
            .as_ref()
            .expect("Expected function, got error."))(arraySizeBytes, domainArray)
    }
    pub unsafe fn cuptiEventDomainGetAttribute(
        &self,
        eventDomain: CUpti_EventDomainID,
        attrib: CUpti_EventDomainAttribute,
        valueSize: *mut usize,
        value: *mut ::std::os::raw::c_void,
    ) -> CUptiResult {
        (self
            .cuptiEventDomainGetAttribute
            .as_ref()
            .expect("Expected function, got error."))(eventDomain, attrib, valueSize, value)
    }
    pub unsafe fn cuptiEventDomainGetNumEvents(
        &self,
        eventDomain: CUpti_EventDomainID,
        numEvents: *mut u32,
    ) -> CUptiResult {
        (self
            .cuptiEventDomainGetNumEvents
            .as_ref()
            .expect("Expected function, got error."))(eventDomain, numEvents)
    }
    pub unsafe fn cuptiEventDomainEnumEvents(
        &self,
        eventDomain: CUpti_EventDomainID,
        arraySizeBytes: *mut usize,
        eventArray: *mut CUpti_EventID,
    ) -> CUptiResult {
        (self
            .cuptiEventDomainEnumEvents
            .as_ref()
            .expect("Expected function, got error."))(
            eventDomain, arraySizeBytes, eventArray
        )
    }
    pub unsafe fn cuptiEventGetAttribute(
        &self,
        event: CUpti_EventID,
        attrib: CUpti_EventAttribute,
        valueSize: *mut usize,
        value: *mut ::std::os::raw::c_void,
    ) -> CUptiResult {
        (self
            .cuptiEventGetAttribute
            .as_ref()
            .expect("Expected function, got error."))(event, attrib, valueSize, value)
    }
    pub unsafe fn cuptiEventGetIdFromName(
        &self,
        device: CUdevice,
        eventName: *const ::std::os::raw::c_char,
        event: *mut CUpti_EventID,
    ) -> CUptiResult {
        (self
            .cuptiEventGetIdFromName
            .as_ref()
            .expect("Expected function, got error."))(device, eventName, event)
    }
    pub unsafe fn cuptiEventGroupCreate(
        &self,
        context: CUcontext,
        eventGroup: *mut CUpti_EventGroup,
        flags: u32,
    ) -> CUptiResult {
        (self
            .cuptiEventGroupCreate
            .as_ref()
            .expect("Expected function, got error."))(context, eventGroup, flags)
    }
    pub unsafe fn cuptiEventGroupDestroy(&self, eventGroup: CUpti_EventGroup) -> CUptiResult {
        (self
            .cuptiEventGroupDestroy
            .as_ref()
            .expect("Expected function, got error."))(eventGroup)
    }
    pub unsafe fn cuptiEventGroupGetAttribute(
        &self,
        eventGroup: CUpti_EventGroup,
        attrib: CUpti_EventGroupAttribute,
        valueSize: *mut usize,
        value: *mut ::std::os::raw::c_void,
    ) -> CUptiResult {
        (self
            .cuptiEventGroupGetAttribute
            .as_ref()
            .expect("Expected function, got error."))(eventGroup, attrib, valueSize, value)
    }
    pub unsafe fn cuptiEventGroupSetAttribute(
        &self,
        eventGroup: CUpti_EventGroup,
        attrib: CUpti_EventGroupAttribute,
        valueSize: usize,
        value: *mut ::std::os::raw::c_void,
    ) -> CUptiResult {
        (self
            .cuptiEventGroupSetAttribute
            .as_ref()
            .expect("Expected function, got error."))(eventGroup, attrib, valueSize, value)
    }
    pub unsafe fn cuptiEventGroupAddEvent(
        &self,
        eventGroup: CUpti_EventGroup,
        event: CUpti_EventID,
    ) -> CUptiResult {
        (self
            .cuptiEventGroupAddEvent
            .as_ref()
            .expect("Expected function, got error."))(eventGroup, event)
    }
    pub unsafe fn cuptiEventGroupRemoveEvent(
        &self,
        eventGroup: CUpti_EventGroup,
        event: CUpti_EventID,
    ) -> CUptiResult {
        (self
            .cuptiEventGroupRemoveEvent
            .as_ref()
            .expect("Expected function, got error."))(eventGroup, event)
    }
    pub unsafe fn cuptiEventGroupRemoveAllEvents(
        &self,
        eventGroup: CUpti_EventGroup,
    ) -> CUptiResult {
        (self
            .cuptiEventGroupRemoveAllEvents
            .as_ref()
            .expect("Expected function, got error."))(eventGroup)
    }
    pub unsafe fn cuptiEventGroupResetAllEvents(
        &self,
        eventGroup: CUpti_EventGroup,
    ) -> CUptiResult {
        (self
            .cuptiEventGroupResetAllEvents
            .as_ref()
            .expect("Expected function, got error."))(eventGroup)
    }
    pub unsafe fn cuptiEventGroupEnable(&self, eventGroup: CUpti_EventGroup) -> CUptiResult {
        (self
            .cuptiEventGroupEnable
            .as_ref()
            .expect("Expected function, got error."))(eventGroup)
    }
    pub unsafe fn cuptiEventGroupDisable(&self, eventGroup: CUpti_EventGroup) -> CUptiResult {
        (self
            .cuptiEventGroupDisable
            .as_ref()
            .expect("Expected function, got error."))(eventGroup)
    }
    pub unsafe fn cuptiEventGroupReadEvent(
        &self,
        eventGroup: CUpti_EventGroup,
        flags: CUpti_ReadEventFlags,
        event: CUpti_EventID,
        eventValueBufferSizeBytes: *mut usize,
        eventValueBuffer: *mut u64,
    ) -> CUptiResult {
        (self
            .cuptiEventGroupReadEvent
            .as_ref()
            .expect("Expected function, got error."))(
            eventGroup,
            flags,
            event,
            eventValueBufferSizeBytes,
            eventValueBuffer,
        )
    }
    pub unsafe fn cuptiEventGroupReadAllEvents(
        &self,
        eventGroup: CUpti_EventGroup,
        flags: CUpti_ReadEventFlags,
        eventValueBufferSizeBytes: *mut usize,
        eventValueBuffer: *mut u64,
        eventIdArraySizeBytes: *mut usize,
        eventIdArray: *mut CUpti_EventID,
        numEventIdsRead: *mut usize,
    ) -> CUptiResult {
        (self
            .cuptiEventGroupReadAllEvents
            .as_ref()
            .expect("Expected function, got error."))(
            eventGroup,
            flags,
            eventValueBufferSizeBytes,
            eventValueBuffer,
            eventIdArraySizeBytes,
            eventIdArray,
            numEventIdsRead,
        )
    }
    pub unsafe fn cuptiEventGroupSetsCreate(
        &self,
        context: CUcontext,
        eventIdArraySizeBytes: usize,
        eventIdArray: *mut CUpti_EventID,
        eventGroupPasses: *mut *mut CUpti_EventGroupSets,
    ) -> CUptiResult {
        (self
            .cuptiEventGroupSetsCreate
            .as_ref()
            .expect("Expected function, got error."))(
            context,
            eventIdArraySizeBytes,
            eventIdArray,
            eventGroupPasses,
        )
    }
    pub unsafe fn cuptiEventGroupSetsDestroy(
        &self,
        eventGroupSets: *mut CUpti_EventGroupSets,
    ) -> CUptiResult {
        (self
            .cuptiEventGroupSetsDestroy
            .as_ref()
            .expect("Expected function, got error."))(eventGroupSets)
    }
    pub unsafe fn cuptiEventGroupSetEnable(
        &self,
        eventGroupSet: *mut CUpti_EventGroupSet,
    ) -> CUptiResult {
        (self
            .cuptiEventGroupSetEnable
            .as_ref()
            .expect("Expected function, got error."))(eventGroupSet)
    }
    pub unsafe fn cuptiEventGroupSetDisable(
        &self,
        eventGroupSet: *mut CUpti_EventGroupSet,
    ) -> CUptiResult {
        (self
            .cuptiEventGroupSetDisable
            .as_ref()
            .expect("Expected function, got error."))(eventGroupSet)
    }
    pub unsafe fn cuptiEnableKernelReplayMode(&self, context: CUcontext) -> CUptiResult {
        (self
            .cuptiEnableKernelReplayMode
            .as_ref()
            .expect("Expected function, got error."))(context)
    }
    pub unsafe fn cuptiDisableKernelReplayMode(&self, context: CUcontext) -> CUptiResult {
        (self
            .cuptiDisableKernelReplayMode
            .as_ref()
            .expect("Expected function, got error."))(context)
    }
    pub unsafe fn cuptiKernelReplaySubscribeUpdate(
        &self,
        updateFunc: CUpti_KernelReplayUpdateFunc,
        customData: *mut ::std::os::raw::c_void,
    ) -> CUptiResult {
        (self
            .cuptiKernelReplaySubscribeUpdate
            .as_ref()
            .expect("Expected function, got error."))(updateFunc, customData)
    }
    pub unsafe fn cuptiGetNumMetrics(&self, numMetrics: *mut u32) -> CUptiResult {
        (self
            .cuptiGetNumMetrics
            .as_ref()
            .expect("Expected function, got error."))(numMetrics)
    }
    pub unsafe fn cuptiEnumMetrics(
        &self,
        arraySizeBytes: *mut usize,
        metricArray: *mut CUpti_MetricID,
    ) -> CUptiResult {
        (self
            .cuptiEnumMetrics
            .as_ref()
            .expect("Expected function, got error."))(arraySizeBytes, metricArray)
    }
    pub unsafe fn cuptiDeviceGetNumMetrics(
        &self,
        device: CUdevice,
        numMetrics: *mut u32,
    ) -> CUptiResult {
        (self
            .cuptiDeviceGetNumMetrics
            .as_ref()
            .expect("Expected function, got error."))(device, numMetrics)
    }
    pub unsafe fn cuptiDeviceEnumMetrics(
        &self,
        device: CUdevice,
        arraySizeBytes: *mut usize,
        metricArray: *mut CUpti_MetricID,
    ) -> CUptiResult {
        (self
            .cuptiDeviceEnumMetrics
            .as_ref()
            .expect("Expected function, got error."))(device, arraySizeBytes, metricArray)
    }
    pub unsafe fn cuptiMetricGetAttribute(
        &self,
        metric: CUpti_MetricID,
        attrib: CUpti_MetricAttribute,
        valueSize: *mut usize,
        value: *mut ::std::os::raw::c_void,
    ) -> CUptiResult {
        (self
            .cuptiMetricGetAttribute
            .as_ref()
            .expect("Expected function, got error."))(metric, attrib, valueSize, value)
    }
    pub unsafe fn cuptiMetricGetIdFromName(
        &self,
        device: CUdevice,
        metricName: *const ::std::os::raw::c_char,
        metric: *mut CUpti_MetricID,
    ) -> CUptiResult {
        (self
            .cuptiMetricGetIdFromName
            .as_ref()
            .expect("Expected function, got error."))(device, metricName, metric)
    }
    pub unsafe fn cuptiMetricGetNumEvents(
        &self,
        metric: CUpti_MetricID,
        numEvents: *mut u32,
    ) -> CUptiResult {
        (self
            .cuptiMetricGetNumEvents
            .as_ref()
            .expect("Expected function, got error."))(metric, numEvents)
    }
    pub unsafe fn cuptiMetricEnumEvents(
        &self,
        metric: CUpti_MetricID,
        eventIdArraySizeBytes: *mut usize,
        eventIdArray: *mut CUpti_EventID,
    ) -> CUptiResult {
        (self
            .cuptiMetricEnumEvents
            .as_ref()
            .expect("Expected function, got error."))(
            metric, eventIdArraySizeBytes, eventIdArray
        )
    }
    pub unsafe fn cuptiMetricGetNumProperties(
        &self,
        metric: CUpti_MetricID,
        numProp: *mut u32,
    ) -> CUptiResult {
        (self
            .cuptiMetricGetNumProperties
            .as_ref()
            .expect("Expected function, got error."))(metric, numProp)
    }
    pub unsafe fn cuptiMetricEnumProperties(
        &self,
        metric: CUpti_MetricID,
        propIdArraySizeBytes: *mut usize,
        propIdArray: *mut CUpti_MetricPropertyID,
    ) -> CUptiResult {
        (self
            .cuptiMetricEnumProperties
            .as_ref()
            .expect("Expected function, got error."))(
            metric, propIdArraySizeBytes, propIdArray
        )
    }
    pub unsafe fn cuptiMetricGetRequiredEventGroupSets(
        &self,
        context: CUcontext,
        metric: CUpti_MetricID,
        eventGroupSets: *mut *mut CUpti_EventGroupSets,
    ) -> CUptiResult {
        (self
            .cuptiMetricGetRequiredEventGroupSets
            .as_ref()
            .expect("Expected function, got error."))(context, metric, eventGroupSets)
    }
    pub unsafe fn cuptiMetricCreateEventGroupSets(
        &self,
        context: CUcontext,
        metricIdArraySizeBytes: usize,
        metricIdArray: *mut CUpti_MetricID,
        eventGroupPasses: *mut *mut CUpti_EventGroupSets,
    ) -> CUptiResult {
        (self
            .cuptiMetricCreateEventGroupSets
            .as_ref()
            .expect("Expected function, got error."))(
            context,
            metricIdArraySizeBytes,
            metricIdArray,
            eventGroupPasses,
        )
    }
    pub unsafe fn cuptiMetricGetValue(
        &self,
        device: CUdevice,
        metric: CUpti_MetricID,
        eventIdArraySizeBytes: usize,
        eventIdArray: *mut CUpti_EventID,
        eventValueArraySizeBytes: usize,
        eventValueArray: *mut u64,
        timeDuration: u64,
        metricValue: *mut CUpti_MetricValue,
    ) -> CUptiResult {
        (self
            .cuptiMetricGetValue
            .as_ref()
            .expect("Expected function, got error."))(
            device,
            metric,
            eventIdArraySizeBytes,
            eventIdArray,
            eventValueArraySizeBytes,
            eventValueArray,
            timeDuration,
            metricValue,
        )
    }
    pub unsafe fn cuptiMetricGetValue2(
        &self,
        metric: CUpti_MetricID,
        eventIdArraySizeBytes: usize,
        eventIdArray: *mut CUpti_EventID,
        eventValueArraySizeBytes: usize,
        eventValueArray: *mut u64,
        propIdArraySizeBytes: usize,
        propIdArray: *mut CUpti_MetricPropertyID,
        propValueArraySizeBytes: usize,
        propValueArray: *mut u64,
        metricValue: *mut CUpti_MetricValue,
    ) -> CUptiResult {
        (self
            .cuptiMetricGetValue2
            .as_ref()
            .expect("Expected function, got error."))(
            metric,
            eventIdArraySizeBytes,
            eventIdArray,
            eventValueArraySizeBytes,
            eventValueArray,
            propIdArraySizeBytes,
            propIdArray,
            propValueArraySizeBytes,
            propValueArray,
            metricValue,
        )
    }
    pub unsafe fn cuptiGetTimestamp(&self, timestamp: *mut u64) -> CUptiResult {
        (self
            .cuptiGetTimestamp
            .as_ref()
            .expect("Expected function, got error."))(timestamp)
    }
    pub unsafe fn cuptiGetTimestamp_v2(
        &self,
        subscriber: CUpti_SubscriberHandle,
        timestamp: *mut u64,
    ) -> CUptiResult {
        (self
            .cuptiGetTimestamp_v2
            .as_ref()
            .expect("Expected function, got error."))(subscriber, timestamp)
    }
    pub unsafe fn cuptiGetContextId(&self, context: CUcontext, contextId: *mut u32) -> CUptiResult {
        (self
            .cuptiGetContextId
            .as_ref()
            .expect("Expected function, got error."))(context, contextId)
    }
    pub unsafe fn cuptiGetStreamId(
        &self,
        context: CUcontext,
        stream: CUstream,
        streamId: *mut u32,
    ) -> CUptiResult {
        (self
            .cuptiGetStreamId
            .as_ref()
            .expect("Expected function, got error."))(context, stream, streamId)
    }
    pub unsafe fn cuptiGetStreamIdEx(
        &self,
        context: CUcontext,
        stream: CUstream,
        perThreadStream: u8,
        streamId: *mut u32,
    ) -> CUptiResult {
        (self
            .cuptiGetStreamIdEx
            .as_ref()
            .expect("Expected function, got error."))(
            context, stream, perThreadStream, streamId
        )
    }
    pub unsafe fn cuptiGetDeviceId(&self, context: CUcontext, deviceId: *mut u32) -> CUptiResult {
        (self
            .cuptiGetDeviceId
            .as_ref()
            .expect("Expected function, got error."))(context, deviceId)
    }
    pub unsafe fn cuptiGetGraphNodeId(&self, node: CUgraphNode, nodeId: *mut u64) -> CUptiResult {
        (self
            .cuptiGetGraphNodeId
            .as_ref()
            .expect("Expected function, got error."))(node, nodeId)
    }
    pub unsafe fn cuptiGetGraphId(&self, graph: CUgraph, pId: *mut u32) -> CUptiResult {
        (self
            .cuptiGetGraphId
            .as_ref()
            .expect("Expected function, got error."))(graph, pId)
    }
    pub unsafe fn cuptiGetGraphExecId(&self, graphExec: CUgraphExec, pId: *mut u32) -> CUptiResult {
        (self
            .cuptiGetGraphExecId
            .as_ref()
            .expect("Expected function, got error."))(graphExec, pId)
    }
    pub unsafe fn cuptiGetCudaEventId(&self, event: CUevent, pEventId: *mut u32) -> CUptiResult {
        (self
            .cuptiGetCudaEventId
            .as_ref()
            .expect("Expected function, got error."))(event, pEventId)
    }
    pub unsafe fn cuptiActivityEnable(&self, kind: CUpti_ActivityKind) -> CUptiResult {
        (self
            .cuptiActivityEnable
            .as_ref()
            .expect("Expected function, got error."))(kind)
    }
    pub unsafe fn cuptiActivityEnableAndDump(&self, kind: CUpti_ActivityKind) -> CUptiResult {
        (self
            .cuptiActivityEnableAndDump
            .as_ref()
            .expect("Expected function, got error."))(kind)
    }
    pub unsafe fn cuptiActivityDisable(&self, kind: CUpti_ActivityKind) -> CUptiResult {
        (self
            .cuptiActivityDisable
            .as_ref()
            .expect("Expected function, got error."))(kind)
    }
    pub unsafe fn cuptiActivityEnable_v2(
        &self,
        subscriber: CUpti_SubscriberHandle,
        kind: CUpti_ActivityKind,
        pActivityConfig: *mut CUpti_ActivityConfig,
    ) -> CUptiResult {
        (self
            .cuptiActivityEnable_v2
            .as_ref()
            .expect("Expected function, got error."))(subscriber, kind, pActivityConfig)
    }
    pub unsafe fn cuptiActivityDisable_v2(
        &self,
        subscriber: CUpti_SubscriberHandle,
        kind: CUpti_ActivityKind,
        pActivityConfig: *mut CUpti_ActivityConfig,
    ) -> CUptiResult {
        (self
            .cuptiActivityDisable_v2
            .as_ref()
            .expect("Expected function, got error."))(subscriber, kind, pActivityConfig)
    }
    pub unsafe fn cuptiActivityEnableAndDump_v2(
        &self,
        subscriber: CUpti_SubscriberHandle,
        kind: CUpti_ActivityKind,
        activityConfig: *mut CUpti_ActivityConfig,
    ) -> CUptiResult {
        (self
            .cuptiActivityEnableAndDump_v2
            .as_ref()
            .expect("Expected function, got error."))(subscriber, kind, activityConfig)
    }
    pub unsafe fn cuptiActivityGetEnabledKinds(
        &self,
        subscriber: CUpti_SubscriberHandle,
        buffer: *mut CUpti_ActivityKind,
        bufferSize: *mut u32,
        enabledKindsCount: *mut u32,
    ) -> CUptiResult {
        (self
            .cuptiActivityGetEnabledKinds
            .as_ref()
            .expect("Expected function, got error."))(
            subscriber,
            buffer,
            bufferSize,
            enabledKindsCount,
        )
    }
    pub unsafe fn cuptiActivityGetStructSize(
        &self,
        activityKind: CUpti_ActivityKind,
        version: u32,
        activityStructSize: *mut usize,
    ) -> CUptiResult {
        (self
            .cuptiActivityGetStructSize
            .as_ref()
            .expect("Expected function, got error."))(
            activityKind, version, activityStructSize
        )
    }
    pub unsafe fn cuptiIsTracingSessionRunning(&self, isRunning: *mut u8) -> CUptiResult {
        (self
            .cuptiIsTracingSessionRunning
            .as_ref()
            .expect("Expected function, got error."))(isRunning)
    }
    pub unsafe fn cuptiActivityEnableContext(
        &self,
        context: CUcontext,
        kind: CUpti_ActivityKind,
    ) -> CUptiResult {
        (self
            .cuptiActivityEnableContext
            .as_ref()
            .expect("Expected function, got error."))(context, kind)
    }
    pub unsafe fn cuptiActivityDisableContext(
        &self,
        context: CUcontext,
        kind: CUpti_ActivityKind,
    ) -> CUptiResult {
        (self
            .cuptiActivityDisableContext
            .as_ref()
            .expect("Expected function, got error."))(context, kind)
    }
    pub unsafe fn cuptiActivityGetNumDroppedRecords(
        &self,
        context: CUcontext,
        streamId: u32,
        dropped: *mut usize,
    ) -> CUptiResult {
        (self
            .cuptiActivityGetNumDroppedRecords
            .as_ref()
            .expect("Expected function, got error."))(context, streamId, dropped)
    }
    pub unsafe fn cuptiActivityGetNumDroppedRecords_v2(
        &self,
        subscriber: CUpti_SubscriberHandle,
        context: CUcontext,
        streamId: u32,
        dropped: *mut usize,
    ) -> CUptiResult {
        (self
            .cuptiActivityGetNumDroppedRecords_v2
            .as_ref()
            .expect("Expected function, got error."))(subscriber, context, streamId, dropped)
    }
    pub unsafe fn cuptiActivityGetNextRecord(
        &self,
        buffer: *mut u8,
        validBufferSizeBytes: usize,
        record: *mut *mut CUpti_Activity,
    ) -> CUptiResult {
        (self
            .cuptiActivityGetNextRecord
            .as_ref()
            .expect("Expected function, got error."))(buffer, validBufferSizeBytes, record)
    }
    pub unsafe fn cuptiActivityGetNextRecord_v2(
        &self,
        subscriber: CUpti_SubscriberHandle,
        buffer: *mut u8,
        validBufferSizeBytes: usize,
        record: *mut *mut CUpti_Activity,
    ) -> CUptiResult {
        (self
            .cuptiActivityGetNextRecord_v2
            .as_ref()
            .expect("Expected function, got error."))(
            subscriber,
            buffer,
            validBufferSizeBytes,
            record,
        )
    }
    pub unsafe fn cuptiActivityRegisterCallbacks(
        &self,
        funcBufferRequested: CUpti_BuffersCallbackRequestFunc,
        funcBufferCompleted: CUpti_BuffersCallbackCompleteFunc,
    ) -> CUptiResult {
        (self
            .cuptiActivityRegisterCallbacks
            .as_ref()
            .expect("Expected function, got error."))(
            funcBufferRequested, funcBufferCompleted
        )
    }
    pub unsafe fn cuptiActivityRegisterCallbacks_v2(
        &self,
        subscriber: CUpti_SubscriberHandle,
        funcBufferRequested: CUpti_BuffersCallbackRequestFunc_v2,
        funcBufferCompleted: CUpti_BuffersCallbackCompleteFunc_v2,
    ) -> CUptiResult {
        (self
            .cuptiActivityRegisterCallbacks_v2
            .as_ref()
            .expect("Expected function, got error."))(
            subscriber,
            funcBufferRequested,
            funcBufferCompleted,
        )
    }
    pub unsafe fn cuptiActivityFlush(
        &self,
        context: CUcontext,
        streamId: u32,
        flag: u32,
    ) -> CUptiResult {
        (self
            .cuptiActivityFlush
            .as_ref()
            .expect("Expected function, got error."))(context, streamId, flag)
    }
    pub unsafe fn cuptiActivityFlushAll(&self, flag: u32) -> CUptiResult {
        (self
            .cuptiActivityFlushAll
            .as_ref()
            .expect("Expected function, got error."))(flag)
    }
    pub unsafe fn cuptiActivityGetAttribute(
        &self,
        attr: CUpti_ActivityAttribute,
        valueSize: *mut usize,
        value: *mut ::std::os::raw::c_void,
    ) -> CUptiResult {
        (self
            .cuptiActivityGetAttribute
            .as_ref()
            .expect("Expected function, got error."))(attr, valueSize, value)
    }
    pub unsafe fn cuptiActivityGetAttribute_v2(
        &self,
        subscriber: CUpti_SubscriberHandle,
        attr: CUpti_ActivityAttribute,
        valueSize: *mut usize,
        value: *mut ::std::os::raw::c_void,
    ) -> CUptiResult {
        (self
            .cuptiActivityGetAttribute_v2
            .as_ref()
            .expect("Expected function, got error."))(subscriber, attr, valueSize, value)
    }
    pub unsafe fn cuptiActivitySetAttribute(
        &self,
        attr: CUpti_ActivityAttribute,
        valueSize: *mut usize,
        value: *mut ::std::os::raw::c_void,
    ) -> CUptiResult {
        (self
            .cuptiActivitySetAttribute
            .as_ref()
            .expect("Expected function, got error."))(attr, valueSize, value)
    }
    pub unsafe fn cuptiActivitySetAttribute_v2(
        &self,
        subscriber: CUpti_SubscriberHandle,
        attr: CUpti_ActivityAttribute,
        valueSize: *mut usize,
        value: *mut ::std::os::raw::c_void,
    ) -> CUptiResult {
        (self
            .cuptiActivitySetAttribute_v2
            .as_ref()
            .expect("Expected function, got error."))(subscriber, attr, valueSize, value)
    }
    pub unsafe fn cuptiActivityConfigureUnifiedMemoryCounter(
        &self,
        config: *mut CUpti_ActivityUnifiedMemoryCounterConfig,
        count: u32,
    ) -> CUptiResult {
        (self
            .cuptiActivityConfigureUnifiedMemoryCounter
            .as_ref()
            .expect("Expected function, got error."))(config, count)
    }
    pub unsafe fn cuptiGetAutoBoostState(
        &self,
        context: CUcontext,
        state: *mut CUpti_ActivityAutoBoostState,
    ) -> CUptiResult {
        (self
            .cuptiGetAutoBoostState
            .as_ref()
            .expect("Expected function, got error."))(context, state)
    }
    pub unsafe fn cuptiActivityConfigurePCSampling(
        &self,
        ctx: CUcontext,
        config: *mut CUpti_ActivityPCSamplingConfig,
    ) -> CUptiResult {
        (self
            .cuptiActivityConfigurePCSampling
            .as_ref()
            .expect("Expected function, got error."))(ctx, config)
    }
    pub unsafe fn cuptiGetLastError(&self) -> CUptiResult {
        (self
            .cuptiGetLastError
            .as_ref()
            .expect("Expected function, got error."))()
    }
    pub unsafe fn cuptiSetThreadIdType(&self, type_: CUpti_ActivityThreadIdType) -> CUptiResult {
        (self
            .cuptiSetThreadIdType
            .as_ref()
            .expect("Expected function, got error."))(type_)
    }
    pub unsafe fn cuptiGetThreadIdType(
        &self,
        type_: *mut CUpti_ActivityThreadIdType,
    ) -> CUptiResult {
        (self
            .cuptiGetThreadIdType
            .as_ref()
            .expect("Expected function, got error."))(type_)
    }
    pub unsafe fn cuptiComputeCapabilitySupported(
        &self,
        major: ::std::os::raw::c_int,
        minor: ::std::os::raw::c_int,
        support: *mut ::std::os::raw::c_int,
    ) -> CUptiResult {
        (self
            .cuptiComputeCapabilitySupported
            .as_ref()
            .expect("Expected function, got error."))(major, minor, support)
    }
    pub unsafe fn cuptiDeviceSupported(
        &self,
        dev: CUdevice,
        support: *mut ::std::os::raw::c_int,
    ) -> CUptiResult {
        (self
            .cuptiDeviceSupported
            .as_ref()
            .expect("Expected function, got error."))(dev, support)
    }
    pub unsafe fn cuptiDeviceVirtualizationMode(
        &self,
        dev: CUdevice,
        mode: *mut CUpti_DeviceVirtualizationMode,
    ) -> CUptiResult {
        (self
            .cuptiDeviceVirtualizationMode
            .as_ref()
            .expect("Expected function, got error."))(dev, mode)
    }
    pub unsafe fn cuptiFinalize(&self) -> CUptiResult {
        (self
            .cuptiFinalize
            .as_ref()
            .expect("Expected function, got error."))()
    }
    pub unsafe fn cuptiActivityPushExternalCorrelationId(
        &self,
        kind: CUpti_ExternalCorrelationKind,
        id: u64,
    ) -> CUptiResult {
        (self
            .cuptiActivityPushExternalCorrelationId
            .as_ref()
            .expect("Expected function, got error."))(kind, id)
    }
    pub unsafe fn cuptiActivityPopExternalCorrelationId(
        &self,
        kind: CUpti_ExternalCorrelationKind,
        lastId: *mut u64,
    ) -> CUptiResult {
        (self
            .cuptiActivityPopExternalCorrelationId
            .as_ref()
            .expect("Expected function, got error."))(kind, lastId)
    }
    pub unsafe fn cuptiActivityPushExternalCorrelationId_v2(
        &self,
        subscriber: CUpti_SubscriberHandle,
        kind: CUpti_ExternalCorrelationKind,
        id: u64,
    ) -> CUptiResult {
        (self
            .cuptiActivityPushExternalCorrelationId_v2
            .as_ref()
            .expect("Expected function, got error."))(subscriber, kind, id)
    }
    pub unsafe fn cuptiActivityPopExternalCorrelationId_v2(
        &self,
        subscriber: CUpti_SubscriberHandle,
        kind: CUpti_ExternalCorrelationKind,
        lastId: *mut u64,
    ) -> CUptiResult {
        (self
            .cuptiActivityPopExternalCorrelationId_v2
            .as_ref()
            .expect("Expected function, got error."))(subscriber, kind, lastId)
    }
    pub unsafe fn cuptiActivityEnableLatencyTimestamps(&self, enable: u8) -> CUptiResult {
        (self
            .cuptiActivityEnableLatencyTimestamps
            .as_ref()
            .expect("Expected function, got error."))(enable)
    }
    pub unsafe fn cuptiActivityFlushPeriod(&self, time: u32) -> CUptiResult {
        (self
            .cuptiActivityFlushPeriod
            .as_ref()
            .expect("Expected function, got error."))(time)
    }
    pub unsafe fn cuptiActivityEnableLaunchAttributes(&self, enable: u8) -> CUptiResult {
        (self
            .cuptiActivityEnableLaunchAttributes
            .as_ref()
            .expect("Expected function, got error."))(enable)
    }
    pub unsafe fn cuptiActivityRegisterTimestampCallback(
        &self,
        funcTimestamp: CUpti_TimestampCallbackFunc,
    ) -> CUptiResult {
        (self
            .cuptiActivityRegisterTimestampCallback
            .as_ref()
            .expect("Expected function, got error."))(funcTimestamp)
    }
    pub unsafe fn cuptiActivityEnableDeviceGraph(&self, enable: u8) -> CUptiResult {
        (self
            .cuptiActivityEnableDeviceGraph
            .as_ref()
            .expect("Expected function, got error."))(enable)
    }
    pub unsafe fn cuptiActivityEnableDriverApi(
        &self,
        cbid: CUpti_CallbackId,
        enable: u8,
    ) -> CUptiResult {
        (self
            .cuptiActivityEnableDriverApi
            .as_ref()
            .expect("Expected function, got error."))(cbid, enable)
    }
    pub unsafe fn cuptiActivityEnableDriverApi_v2(
        &self,
        subscriber: CUpti_SubscriberHandle,
        cbid: CUpti_CallbackId,
        enable: u8,
    ) -> CUptiResult {
        (self
            .cuptiActivityEnableDriverApi_v2
            .as_ref()
            .expect("Expected function, got error."))(subscriber, cbid, enable)
    }
    pub unsafe fn cuptiActivityEnableRuntimeApi(
        &self,
        cbid: CUpti_CallbackId,
        enable: u8,
    ) -> CUptiResult {
        (self
            .cuptiActivityEnableRuntimeApi
            .as_ref()
            .expect("Expected function, got error."))(cbid, enable)
    }
    pub unsafe fn cuptiActivityEnableRuntimeApi_v2(
        &self,
        subscriber: CUpti_SubscriberHandle,
        cbid: CUpti_CallbackId,
        enable: u8,
    ) -> CUptiResult {
        (self
            .cuptiActivityEnableRuntimeApi_v2
            .as_ref()
            .expect("Expected function, got error."))(subscriber, cbid, enable)
    }
    pub unsafe fn cuptiActivityEnableHWTrace(&self, enable: u8) -> CUptiResult {
        (self
            .cuptiActivityEnableHWTrace
            .as_ref()
            .expect("Expected function, got error."))(enable)
    }
    pub unsafe fn cuptiActivityEnableAllSyncRecords(&self, enable: u8) -> CUptiResult {
        (self
            .cuptiActivityEnableAllSyncRecords
            .as_ref()
            .expect("Expected function, got error."))(enable)
    }
    pub unsafe fn cuptiActivityEnableCudaEventDeviceTimestamps(&self, enable: u8) -> CUptiResult {
        (self
            .cuptiActivityEnableCudaEventDeviceTimestamps
            .as_ref()
            .expect("Expected function, got error."))(enable)
    }
    pub unsafe fn cuptiPCSamplingSetConfigurationAttribute(
        &self,
        pParams: *mut CUpti_PCSamplingConfigurationInfoParams,
    ) -> CUptiResult {
        (self
            .cuptiPCSamplingSetConfigurationAttribute
            .as_ref()
            .expect("Expected function, got error."))(pParams)
    }
    pub unsafe fn cuptiPCSamplingGetConfigurationAttribute(
        &self,
        pParams: *mut CUpti_PCSamplingConfigurationInfoParams,
    ) -> CUptiResult {
        (self
            .cuptiPCSamplingGetConfigurationAttribute
            .as_ref()
            .expect("Expected function, got error."))(pParams)
    }
    pub unsafe fn cuptiPCSamplingGetData(
        &self,
        pParams: *mut CUpti_PCSamplingGetDataParams,
    ) -> CUptiResult {
        (self
            .cuptiPCSamplingGetData
            .as_ref()
            .expect("Expected function, got error."))(pParams)
    }
    pub unsafe fn cuptiPCSamplingEnable(
        &self,
        pParams: *mut CUpti_PCSamplingEnableParams,
    ) -> CUptiResult {
        (self
            .cuptiPCSamplingEnable
            .as_ref()
            .expect("Expected function, got error."))(pParams)
    }
    pub unsafe fn cuptiPCSamplingDisable(
        &self,
        pParams: *mut CUpti_PCSamplingDisableParams,
    ) -> CUptiResult {
        (self
            .cuptiPCSamplingDisable
            .as_ref()
            .expect("Expected function, got error."))(pParams)
    }
    pub unsafe fn cuptiPCSamplingStart(
        &self,
        pParams: *mut CUpti_PCSamplingStartParams,
    ) -> CUptiResult {
        (self
            .cuptiPCSamplingStart
            .as_ref()
            .expect("Expected function, got error."))(pParams)
    }
    pub unsafe fn cuptiPCSamplingStop(
        &self,
        pParams: *mut CUpti_PCSamplingStopParams,
    ) -> CUptiResult {
        (self
            .cuptiPCSamplingStop
            .as_ref()
            .expect("Expected function, got error."))(pParams)
    }
    pub unsafe fn cuptiPCSamplingGetNumStallReasons(
        &self,
        pParams: *mut CUpti_PCSamplingGetNumStallReasonsParams,
    ) -> CUptiResult {
        (self
            .cuptiPCSamplingGetNumStallReasons
            .as_ref()
            .expect("Expected function, got error."))(pParams)
    }
    pub unsafe fn cuptiPCSamplingGetStallReasons(
        &self,
        pParams: *mut CUpti_PCSamplingGetStallReasonsParams,
    ) -> CUptiResult {
        (self
            .cuptiPCSamplingGetStallReasons
            .as_ref()
            .expect("Expected function, got error."))(pParams)
    }
    pub unsafe fn cuptiGetSassToSourceCorrelation(
        &self,
        pParams: *mut CUpti_GetSassToSourceCorrelationParams,
    ) -> CUptiResult {
        (self
            .cuptiGetSassToSourceCorrelation
            .as_ref()
            .expect("Expected function, got error."))(pParams)
    }
    pub unsafe fn cuptiGetCubinCrc(&self, pParams: *mut CUpti_GetCubinCrcParams) -> CUptiResult {
        (self
            .cuptiGetCubinCrc
            .as_ref()
            .expect("Expected function, got error."))(pParams)
    }
    pub unsafe fn cuptiRegisterComputeCrcCallback(
        &self,
        funcComputeCubinCrc: CUpti_ComputeCrcCallbackFunc,
    ) -> CUptiResult {
        (self
            .cuptiRegisterComputeCrcCallback
            .as_ref()
            .expect("Expected function, got error."))(funcComputeCubinCrc)
    }
    pub unsafe fn cuptiPmSamplingSetConfig(
        &self,
        pParams: *mut CUpti_PmSampling_SetConfig_Params,
    ) -> CUptiResult {
        (self
            .cuptiPmSamplingSetConfig
            .as_ref()
            .expect("Expected function, got error."))(pParams)
    }
    pub unsafe fn cuptiPmSamplingEnable(
        &self,
        pParams: *mut CUpti_PmSampling_Enable_Params,
    ) -> CUptiResult {
        (self
            .cuptiPmSamplingEnable
            .as_ref()
            .expect("Expected function, got error."))(pParams)
    }
    pub unsafe fn cuptiPmSamplingDisable(
        &self,
        pParams: *mut CUpti_PmSampling_Disable_Params,
    ) -> CUptiResult {
        (self
            .cuptiPmSamplingDisable
            .as_ref()
            .expect("Expected function, got error."))(pParams)
    }
    pub unsafe fn cuptiPmSamplingStart(
        &self,
        pParams: *mut CUpti_PmSampling_Start_Params,
    ) -> CUptiResult {
        (self
            .cuptiPmSamplingStart
            .as_ref()
            .expect("Expected function, got error."))(pParams)
    }
    pub unsafe fn cuptiPmSamplingStop(
        &self,
        pParams: *mut CUpti_PmSampling_Stop_Params,
    ) -> CUptiResult {
        (self
            .cuptiPmSamplingStop
            .as_ref()
            .expect("Expected function, got error."))(pParams)
    }
    pub unsafe fn cuptiPmSamplingDecodeData(
        &self,
        pParams: *mut CUpti_PmSampling_DecodeData_Params,
    ) -> CUptiResult {
        (self
            .cuptiPmSamplingDecodeData
            .as_ref()
            .expect("Expected function, got error."))(pParams)
    }
    pub unsafe fn cuptiPmSamplingGetCounterAvailability(
        &self,
        pParams: *mut CUpti_PmSampling_GetCounterAvailability_Params,
    ) -> CUptiResult {
        (self
            .cuptiPmSamplingGetCounterAvailability
            .as_ref()
            .expect("Expected function, got error."))(pParams)
    }
    pub unsafe fn cuptiPmSamplingGetCounterDataSize(
        &self,
        pParams: *mut CUpti_PmSampling_GetCounterDataSize_Params,
    ) -> CUptiResult {
        (self
            .cuptiPmSamplingGetCounterDataSize
            .as_ref()
            .expect("Expected function, got error."))(pParams)
    }
    pub unsafe fn cuptiPmSamplingCounterDataImageInitialize(
        &self,
        pParams: *mut CUpti_PmSampling_CounterDataImage_Initialize_Params,
    ) -> CUptiResult {
        (self
            .cuptiPmSamplingCounterDataImageInitialize
            .as_ref()
            .expect("Expected function, got error."))(pParams)
    }
    pub unsafe fn cuptiPmSamplingGetCounterDataInfo(
        &self,
        pParams: *mut CUpti_PmSampling_GetCounterDataInfo_Params,
    ) -> CUptiResult {
        (self
            .cuptiPmSamplingGetCounterDataInfo
            .as_ref()
            .expect("Expected function, got error."))(pParams)
    }
    pub unsafe fn cuptiPmSamplingCounterDataGetSampleInfo(
        &self,
        pParams: *mut CUpti_PmSampling_CounterData_GetSampleInfo_Params,
    ) -> CUptiResult {
        (self
            .cuptiPmSamplingCounterDataGetSampleInfo
            .as_ref()
            .expect("Expected function, got error."))(pParams)
    }
    pub unsafe fn cuptiProfilerInitialize(
        &self,
        pParams: *mut CUpti_Profiler_Initialize_Params,
    ) -> CUptiResult {
        (self
            .cuptiProfilerInitialize
            .as_ref()
            .expect("Expected function, got error."))(pParams)
    }
    pub unsafe fn cuptiProfilerDeInitialize(
        &self,
        pParams: *mut CUpti_Profiler_DeInitialize_Params,
    ) -> CUptiResult {
        (self
            .cuptiProfilerDeInitialize
            .as_ref()
            .expect("Expected function, got error."))(pParams)
    }
    pub unsafe fn cuptiProfilerCounterDataImageCalculateSize(
        &self,
        pParams: *mut CUpti_Profiler_CounterDataImage_CalculateSize_Params,
    ) -> CUptiResult {
        (self
            .cuptiProfilerCounterDataImageCalculateSize
            .as_ref()
            .expect("Expected function, got error."))(pParams)
    }
    pub unsafe fn cuptiProfilerCounterDataImageInitialize(
        &self,
        pParams: *mut CUpti_Profiler_CounterDataImage_Initialize_Params,
    ) -> CUptiResult {
        (self
            .cuptiProfilerCounterDataImageInitialize
            .as_ref()
            .expect("Expected function, got error."))(pParams)
    }
    pub unsafe fn cuptiProfilerCounterDataImageCalculateScratchBufferSize(
        &self,
        pParams: *mut CUpti_Profiler_CounterDataImage_CalculateScratchBufferSize_Params,
    ) -> CUptiResult {
        (self
            .cuptiProfilerCounterDataImageCalculateScratchBufferSize
            .as_ref()
            .expect("Expected function, got error."))(pParams)
    }
    pub unsafe fn cuptiProfilerCounterDataImageInitializeScratchBuffer(
        &self,
        pParams: *mut CUpti_Profiler_CounterDataImage_InitializeScratchBuffer_Params,
    ) -> CUptiResult {
        (self
            .cuptiProfilerCounterDataImageInitializeScratchBuffer
            .as_ref()
            .expect("Expected function, got error."))(pParams)
    }
    pub unsafe fn cuptiProfilerBeginSession(
        &self,
        pParams: *mut CUpti_Profiler_BeginSession_Params,
    ) -> CUptiResult {
        (self
            .cuptiProfilerBeginSession
            .as_ref()
            .expect("Expected function, got error."))(pParams)
    }
    pub unsafe fn cuptiProfilerEndSession(
        &self,
        pParams: *mut CUpti_Profiler_EndSession_Params,
    ) -> CUptiResult {
        (self
            .cuptiProfilerEndSession
            .as_ref()
            .expect("Expected function, got error."))(pParams)
    }
    pub unsafe fn cuptiProfilerSetConfig(
        &self,
        pParams: *mut CUpti_Profiler_SetConfig_Params,
    ) -> CUptiResult {
        (self
            .cuptiProfilerSetConfig
            .as_ref()
            .expect("Expected function, got error."))(pParams)
    }
    pub unsafe fn cuptiProfilerUnsetConfig(
        &self,
        pParams: *mut CUpti_Profiler_UnsetConfig_Params,
    ) -> CUptiResult {
        (self
            .cuptiProfilerUnsetConfig
            .as_ref()
            .expect("Expected function, got error."))(pParams)
    }
    pub unsafe fn cuptiProfilerBeginPass(
        &self,
        pParams: *mut CUpti_Profiler_BeginPass_Params,
    ) -> CUptiResult {
        (self
            .cuptiProfilerBeginPass
            .as_ref()
            .expect("Expected function, got error."))(pParams)
    }
    pub unsafe fn cuptiProfilerEndPass(
        &self,
        pParams: *mut CUpti_Profiler_EndPass_Params,
    ) -> CUptiResult {
        (self
            .cuptiProfilerEndPass
            .as_ref()
            .expect("Expected function, got error."))(pParams)
    }
    pub unsafe fn cuptiProfilerEnableProfiling(
        &self,
        pParams: *mut CUpti_Profiler_EnableProfiling_Params,
    ) -> CUptiResult {
        (self
            .cuptiProfilerEnableProfiling
            .as_ref()
            .expect("Expected function, got error."))(pParams)
    }
    pub unsafe fn cuptiProfilerDisableProfiling(
        &self,
        pParams: *mut CUpti_Profiler_DisableProfiling_Params,
    ) -> CUptiResult {
        (self
            .cuptiProfilerDisableProfiling
            .as_ref()
            .expect("Expected function, got error."))(pParams)
    }
    pub unsafe fn cuptiProfilerIsPassCollected(
        &self,
        pParams: *mut CUpti_Profiler_IsPassCollected_Params,
    ) -> CUptiResult {
        (self
            .cuptiProfilerIsPassCollected
            .as_ref()
            .expect("Expected function, got error."))(pParams)
    }
    pub unsafe fn cuptiProfilerFlushCounterData(
        &self,
        pParams: *mut CUpti_Profiler_FlushCounterData_Params,
    ) -> CUptiResult {
        (self
            .cuptiProfilerFlushCounterData
            .as_ref()
            .expect("Expected function, got error."))(pParams)
    }
    pub unsafe fn cuptiProfilerPushRange(
        &self,
        pParams: *mut CUpti_Profiler_PushRange_Params,
    ) -> CUptiResult {
        (self
            .cuptiProfilerPushRange
            .as_ref()
            .expect("Expected function, got error."))(pParams)
    }
    pub unsafe fn cuptiProfilerPopRange(
        &self,
        pParams: *mut CUpti_Profiler_PopRange_Params,
    ) -> CUptiResult {
        (self
            .cuptiProfilerPopRange
            .as_ref()
            .expect("Expected function, got error."))(pParams)
    }
    pub unsafe fn cuptiProfilerGetCounterAvailability(
        &self,
        pParams: *mut CUpti_Profiler_GetCounterAvailability_Params,
    ) -> CUptiResult {
        (self
            .cuptiProfilerGetCounterAvailability
            .as_ref()
            .expect("Expected function, got error."))(pParams)
    }
    pub unsafe fn cuptiProfilerDeviceSupported(
        &self,
        pParams: *mut CUpti_Profiler_DeviceSupported_Params,
    ) -> CUptiResult {
        (self
            .cuptiProfilerDeviceSupported
            .as_ref()
            .expect("Expected function, got error."))(pParams)
    }
    pub unsafe fn cuptiClockControlGetStatus(
        &self,
        ctx: CUcontext,
        pStatus: *mut CUpti_ClockControl_Status,
    ) -> CUptiResult {
        (self
            .cuptiClockControlGetStatus
            .as_ref()
            .expect("Expected function, got error."))(ctx, pStatus)
    }
    pub unsafe fn cuptiClockControlLock(
        &self,
        ctx: CUcontext,
        mode: CUpti_ClockControl_Mode,
    ) -> CUptiResult {
        (self
            .cuptiClockControlLock
            .as_ref()
            .expect("Expected function, got error."))(ctx, mode)
    }
    pub unsafe fn cuptiClockControlUnlock(&self) -> CUptiResult {
        (self
            .cuptiClockControlUnlock
            .as_ref()
            .expect("Expected function, got error."))()
    }
    pub unsafe fn cuptiProfilerHostInitialize(
        &self,
        pParams: *mut CUpti_Profiler_Host_Initialize_Params,
    ) -> CUptiResult {
        (self
            .cuptiProfilerHostInitialize
            .as_ref()
            .expect("Expected function, got error."))(pParams)
    }
    pub unsafe fn cuptiProfilerHostDeinitialize(
        &self,
        pParams: *mut CUpti_Profiler_Host_Deinitialize_Params,
    ) -> CUptiResult {
        (self
            .cuptiProfilerHostDeinitialize
            .as_ref()
            .expect("Expected function, got error."))(pParams)
    }
    pub unsafe fn cuptiProfilerHostGetSupportedChips(
        &self,
        pParams: *mut CUpti_Profiler_Host_GetSupportedChips_Params,
    ) -> CUptiResult {
        (self
            .cuptiProfilerHostGetSupportedChips
            .as_ref()
            .expect("Expected function, got error."))(pParams)
    }
    pub unsafe fn cuptiProfilerHostGetBaseMetrics(
        &self,
        pParams: *mut CUpti_Profiler_Host_GetBaseMetrics_Params,
    ) -> CUptiResult {
        (self
            .cuptiProfilerHostGetBaseMetrics
            .as_ref()
            .expect("Expected function, got error."))(pParams)
    }
    pub unsafe fn cuptiProfilerHostGetSubMetrics(
        &self,
        pParams: *mut CUpti_Profiler_Host_GetSubMetrics_Params,
    ) -> CUptiResult {
        (self
            .cuptiProfilerHostGetSubMetrics
            .as_ref()
            .expect("Expected function, got error."))(pParams)
    }
    pub unsafe fn cuptiProfilerHostGetMetricProperties(
        &self,
        pParams: *mut CUpti_Profiler_Host_GetMetricProperties_Params,
    ) -> CUptiResult {
        (self
            .cuptiProfilerHostGetMetricProperties
            .as_ref()
            .expect("Expected function, got error."))(pParams)
    }
    pub unsafe fn cuptiProfilerHostGetRangeName(
        &self,
        pParams: *mut CUpti_Profiler_Host_GetRangeName_Params,
    ) -> CUptiResult {
        (self
            .cuptiProfilerHostGetRangeName
            .as_ref()
            .expect("Expected function, got error."))(pParams)
    }
    pub unsafe fn cuptiProfilerHostEvaluateToGpuValues(
        &self,
        pParams: *mut CUpti_Profiler_Host_EvaluateToGpuValues_Params,
    ) -> CUptiResult {
        (self
            .cuptiProfilerHostEvaluateToGpuValues
            .as_ref()
            .expect("Expected function, got error."))(pParams)
    }
    pub unsafe fn cuptiProfilerHostConfigAddMetrics(
        &self,
        pParams: *mut CUpti_Profiler_Host_ConfigAddMetrics_Params,
    ) -> CUptiResult {
        (self
            .cuptiProfilerHostConfigAddMetrics
            .as_ref()
            .expect("Expected function, got error."))(pParams)
    }
    pub unsafe fn cuptiProfilerHostGetConfigImageSize(
        &self,
        pParams: *mut CUpti_Profiler_Host_GetConfigImageSize_Params,
    ) -> CUptiResult {
        (self
            .cuptiProfilerHostGetConfigImageSize
            .as_ref()
            .expect("Expected function, got error."))(pParams)
    }
    pub unsafe fn cuptiProfilerHostGetConfigImage(
        &self,
        pParams: *mut CUpti_Profiler_Host_GetConfigImage_Params,
    ) -> CUptiResult {
        (self
            .cuptiProfilerHostGetConfigImage
            .as_ref()
            .expect("Expected function, got error."))(pParams)
    }
    pub unsafe fn cuptiProfilerHostGetNumOfPasses(
        &self,
        pParams: *mut CUpti_Profiler_Host_GetNumOfPasses_Params,
    ) -> CUptiResult {
        (self
            .cuptiProfilerHostGetNumOfPasses
            .as_ref()
            .expect("Expected function, got error."))(pParams)
    }
    pub unsafe fn cuptiProfilerHostGetMaxNumHardwareMetricsPerPass(
        &self,
        pParams: *mut CUpti_Profiler_Host_GetMaxNumHardwareMetricsPerPass_Params,
    ) -> CUptiResult {
        (self
            .cuptiProfilerHostGetMaxNumHardwareMetricsPerPass
            .as_ref()
            .expect("Expected function, got error."))(pParams)
    }
    pub unsafe fn cuptiProfilerHostGetSinglePassSets(
        &self,
        pParams: *mut CUpti_Profiler_Host_GetSinglePassSets_Params,
    ) -> CUptiResult {
        (self
            .cuptiProfilerHostGetSinglePassSets
            .as_ref()
            .expect("Expected function, got error."))(pParams)
    }
    pub unsafe fn cuptiProfilerHostGetMetricsInSinglePassSet(
        &self,
        pParams: *mut CUpti_Profiler_Host_GetMetricsInSinglePassSet_Params,
    ) -> CUptiResult {
        (self
            .cuptiProfilerHostGetMetricsInSinglePassSet
            .as_ref()
            .expect("Expected function, got error."))(pParams)
    }
    pub unsafe fn cuptiProfilerHostSetDevicePartitionInfo(
        &self,
        pParams: *mut CUpti_Profiler_Host_SetDevicePartitionInfo_Params,
    ) -> CUptiResult {
        (self
            .cuptiProfilerHostSetDevicePartitionInfo
            .as_ref()
            .expect("Expected function, got error."))(pParams)
    }
    pub unsafe fn cuptiRangeProfilerSetConfig(
        &self,
        pParams: *mut CUpti_RangeProfiler_SetConfig_Params,
    ) -> CUptiResult {
        (self
            .cuptiRangeProfilerSetConfig
            .as_ref()
            .expect("Expected function, got error."))(pParams)
    }
    pub unsafe fn cuptiRangeProfilerEnable(
        &self,
        pParams: *mut CUpti_RangeProfiler_Enable_Params,
    ) -> CUptiResult {
        (self
            .cuptiRangeProfilerEnable
            .as_ref()
            .expect("Expected function, got error."))(pParams)
    }
    pub unsafe fn cuptiRangeProfilerDisable(
        &self,
        pParams: *mut CUpti_RangeProfiler_Disable_Params,
    ) -> CUptiResult {
        (self
            .cuptiRangeProfilerDisable
            .as_ref()
            .expect("Expected function, got error."))(pParams)
    }
    pub unsafe fn cuptiRangeProfilerStart(
        &self,
        pParams: *mut CUpti_RangeProfiler_Start_Params,
    ) -> CUptiResult {
        (self
            .cuptiRangeProfilerStart
            .as_ref()
            .expect("Expected function, got error."))(pParams)
    }
    pub unsafe fn cuptiRangeProfilerStop(
        &self,
        pParams: *mut CUpti_RangeProfiler_Stop_Params,
    ) -> CUptiResult {
        (self
            .cuptiRangeProfilerStop
            .as_ref()
            .expect("Expected function, got error."))(pParams)
    }
    pub unsafe fn cuptiRangeProfilerPushRange(
        &self,
        pParams: *mut CUpti_RangeProfiler_PushRange_Params,
    ) -> CUptiResult {
        (self
            .cuptiRangeProfilerPushRange
            .as_ref()
            .expect("Expected function, got error."))(pParams)
    }
    pub unsafe fn cuptiRangeProfilerPopRange(
        &self,
        pParams: *mut CUpti_RangeProfiler_PopRange_Params,
    ) -> CUptiResult {
        (self
            .cuptiRangeProfilerPopRange
            .as_ref()
            .expect("Expected function, got error."))(pParams)
    }
    pub unsafe fn cuptiRangeProfilerDecodeData(
        &self,
        pParams: *mut CUpti_RangeProfiler_DecodeData_Params,
    ) -> CUptiResult {
        (self
            .cuptiRangeProfilerDecodeData
            .as_ref()
            .expect("Expected function, got error."))(pParams)
    }
    pub unsafe fn cuptiRangeProfilerGetCounterDataSize(
        &self,
        pParams: *mut CUpti_RangeProfiler_GetCounterDataSize_Params,
    ) -> CUptiResult {
        (self
            .cuptiRangeProfilerGetCounterDataSize
            .as_ref()
            .expect("Expected function, got error."))(pParams)
    }
    pub unsafe fn cuptiRangeProfilerCounterDataImageInitialize(
        &self,
        pParams: *mut CUpti_RangeProfiler_CounterDataImage_Initialize_Params,
    ) -> CUptiResult {
        (self
            .cuptiRangeProfilerCounterDataImageInitialize
            .as_ref()
            .expect("Expected function, got error."))(pParams)
    }
    pub unsafe fn cuptiRangeProfilerGetCounterDataInfo(
        &self,
        pParams: *mut CUpti_RangeProfiler_GetCounterDataInfo_Params,
    ) -> CUptiResult {
        (self
            .cuptiRangeProfilerGetCounterDataInfo
            .as_ref()
            .expect("Expected function, got error."))(pParams)
    }
    pub unsafe fn cuptiRangeProfilerCounterDataGetRangeInfo(
        &self,
        pParams: *mut CUpti_RangeProfiler_CounterData_GetRangeInfo_Params,
    ) -> CUptiResult {
        (self
            .cuptiRangeProfilerCounterDataGetRangeInfo
            .as_ref()
            .expect("Expected function, got error."))(pParams)
    }
    pub unsafe fn cuptiRangeProfilerGetDevicePartitionInfo(
        &self,
        pParams: *mut CUpti_RangeProfiler_GetDevicePartitionInfo_Params,
    ) -> CUptiResult {
        (self
            .cuptiRangeProfilerGetDevicePartitionInfo
            .as_ref()
            .expect("Expected function, got error."))(pParams)
    }
    pub unsafe fn cuptiSassMetricsGetNumOfMetrics(
        &self,
        pParams: *mut CUpti_SassMetrics_GetNumOfMetrics_Params,
    ) -> CUptiResult {
        (self
            .cuptiSassMetricsGetNumOfMetrics
            .as_ref()
            .expect("Expected function, got error."))(pParams)
    }
    pub unsafe fn cuptiSassMetricsGetMetrics(
        &self,
        pParams: *mut CUpti_SassMetrics_GetMetrics_Params,
    ) -> CUptiResult {
        (self
            .cuptiSassMetricsGetMetrics
            .as_ref()
            .expect("Expected function, got error."))(pParams)
    }
    pub unsafe fn cuptiSassMetricsGetProperties(
        &self,
        pParams: *mut CUpti_SassMetrics_GetProperties_Params,
    ) -> CUptiResult {
        (self
            .cuptiSassMetricsGetProperties
            .as_ref()
            .expect("Expected function, got error."))(pParams)
    }
    pub unsafe fn cuptiSassMetricsSetConfig(
        &self,
        pParams: *mut CUpti_SassMetricsSetConfig_Params,
    ) -> CUptiResult {
        (self
            .cuptiSassMetricsSetConfig
            .as_ref()
            .expect("Expected function, got error."))(pParams)
    }
    pub unsafe fn cuptiSassMetricsUnsetConfig(
        &self,
        pParams: *mut CUpti_SassMetricsUnsetConfig_Params,
    ) -> CUptiResult {
        (self
            .cuptiSassMetricsUnsetConfig
            .as_ref()
            .expect("Expected function, got error."))(pParams)
    }
    pub unsafe fn cuptiSassMetricsEnable(
        &self,
        pParams: *mut CUpti_SassMetricsEnable_Params,
    ) -> CUptiResult {
        (self
            .cuptiSassMetricsEnable
            .as_ref()
            .expect("Expected function, got error."))(pParams)
    }
    pub unsafe fn cuptiSassMetricsDisable(
        &self,
        pParams: *mut CUpti_SassMetricsDisable_Params,
    ) -> CUptiResult {
        (self
            .cuptiSassMetricsDisable
            .as_ref()
            .expect("Expected function, got error."))(pParams)
    }
    pub unsafe fn cuptiSassMetricsGetDataProperties(
        &self,
        pParams: *mut CUpti_SassMetricsGetDataProperties_Params,
    ) -> CUptiResult {
        (self
            .cuptiSassMetricsGetDataProperties
            .as_ref()
            .expect("Expected function, got error."))(pParams)
    }
    pub unsafe fn cuptiSassMetricsFlushData(
        &self,
        pParams: *mut CUpti_SassMetricsFlushData_Params,
    ) -> CUptiResult {
        (self
            .cuptiSassMetricsFlushData
            .as_ref()
            .expect("Expected function, got error."))(pParams)
    }
    pub unsafe fn cuptiCheckpointSave(&self, handle: *mut CUpti_Checkpoint) -> CUptiResult {
        (self
            .cuptiCheckpointSave
            .as_ref()
            .expect("Expected function, got error."))(handle)
    }
    pub unsafe fn cuptiCheckpointRestore(&self, handle: *mut CUpti_Checkpoint) -> CUptiResult {
        (self
            .cuptiCheckpointRestore
            .as_ref()
            .expect("Expected function, got error."))(handle)
    }
    pub unsafe fn cuptiCheckpointFree(&self, handle: *mut CUpti_Checkpoint) -> CUptiResult {
        (self
            .cuptiCheckpointFree
            .as_ref()
            .expect("Expected function, got error."))(handle)
    }
    pub unsafe fn cuptiDeviceGetChipName(
        &self,
        pParams: *mut CUpti_Device_GetChipName_Params,
    ) -> CUptiResult {
        (self
            .cuptiDeviceGetChipName
            .as_ref()
            .expect("Expected function, got error."))(pParams)
    }
}
