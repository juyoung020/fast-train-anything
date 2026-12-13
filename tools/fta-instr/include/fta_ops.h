#pragma once
#include <stdint.h>
typedef uint64_t (*fta_op_begin_fn)(const char*, const void*, uint32_t);
typedef void (*fta_op_end_fn)(uint64_t);
