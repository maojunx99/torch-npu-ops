// Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
#ifndef LASER_ATTENTION_LAYOUT_H_
#define LASER_ATTENTION_LAYOUT_H_

namespace LaserAttentionLayout {
enum CompactMode : int {
    LEGACY_ND = 0,
    COMPACT_ND = 1,
    COMPACT_KEY_NZ = 2,
};
inline constexpr char PACKED_KEY_LAYOUT[] = "BNSD_KNZ";
}
#endif
