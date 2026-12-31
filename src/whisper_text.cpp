#include "whisper_text.hpp"

#include <algorithm>
#include <fstream>
#include <gufo/ext/json.hpp>
#include <iterator>
#include <limits>
#include <stdexcept>

namespace whisper_turbo {
namespace {

constexpr auto kNoToken = std::numeric_limits<std::uint32_t>::max();

enum class Kind { Letter, Number, Space, Other };

struct Range {
  char32_t first;
  char32_t last;
  Kind kind;
};

// Generated from Unicode 17.0.0 General_Category. Coalesce adjacent code
// points >= U+0080 with the same category prefix (L or N); omit all others.
/*
UNICODE LICENSE V3

COPYRIGHT AND PERMISSION NOTICE
Copyright © 1991-2026 Unicode, Inc.

NOTICE TO USER: Carefully read the following legal agreement. BY
DOWNLOADING, INSTALLING, COPYING OR OTHERWISE USING DATA FILES, AND/OR
SOFTWARE, YOU UNEQUIVOCALLY ACCEPT, AND AGREE TO BE BOUND BY, ALL OF THE
TERMS AND CONDITIONS OF THIS AGREEMENT. IF YOU DO NOT AGREE, DO NOT
DOWNLOAD, INSTALL, COPY, DISTRIBUTE OR USE THE DATA FILES OR SOFTWARE.

Permission is hereby granted, free of charge, to any person obtaining a
copy of data files and any associated documentation (the "Data Files") or
software and any associated documentation (the "Software") to deal in the
Data Files or Software without restriction, including without limitation
the rights to use, copy, modify, merge, publish, distribute, and/or sell
copies of the Data Files or Software, and to permit persons to whom the
Data Files or Software are furnished to do so, provided that either (a)
this copyright and permission notice appear with all copies of the Data
Files or Software, or (b) this copyright and permission notice appear in
associated Documentation.

THE DATA FILES AND SOFTWARE ARE PROVIDED "AS IS", WITHOUT WARRANTY OF ANY
KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT OF
THIRD PARTY RIGHTS.

IN NO EVENT SHALL THE COPYRIGHT HOLDER OR HOLDERS INCLUDED IN THIS NOTICE
BE LIABLE FOR ANY CLAIM, OR ANY SPECIAL INDIRECT OR CONSEQUENTIAL DAMAGES,
OR ANY DAMAGES WHATSOEVER RESULTING FROM LOSS OF USE, DATA OR PROFITS,
WHETHER IN AN ACTION OF CONTRACT, NEGLIGENCE OR OTHER TORTIOUS ACTION,
ARISING OUT OF OR IN CONNECTION WITH THE USE OR PERFORMANCE OF THE DATA
FILES OR SOFTWARE.

Except as contained in this notice, the name of a copyright holder shall
not be used in advertising or otherwise to promote the sale, use or other
dealings in these Data Files or Software without prior written
authorization of the copyright holder.
*/
constexpr Range kLetterAndNumberRanges[] = {
  {0xaa, 0xaa, Kind::Letter}, {0xb2, 0xb3, Kind::Number},
  {0xb5, 0xb5, Kind::Letter}, {0xb9, 0xb9, Kind::Number},
  {0xba, 0xba, Kind::Letter}, {0xbc, 0xbe, Kind::Number},
  {0xc0, 0xd6, Kind::Letter}, {0xd8, 0xf6, Kind::Letter},
  {0xf8, 0x2c1, Kind::Letter}, {0x2c6, 0x2d1, Kind::Letter},
  {0x2e0, 0x2e4, Kind::Letter}, {0x2ec, 0x2ec, Kind::Letter},
  {0x2ee, 0x2ee, Kind::Letter}, {0x370, 0x374, Kind::Letter},
  {0x376, 0x377, Kind::Letter}, {0x37a, 0x37d, Kind::Letter},
  {0x37f, 0x37f, Kind::Letter}, {0x386, 0x386, Kind::Letter},
  {0x388, 0x38a, Kind::Letter}, {0x38c, 0x38c, Kind::Letter},
  {0x38e, 0x3a1, Kind::Letter}, {0x3a3, 0x3f5, Kind::Letter},
  {0x3f7, 0x481, Kind::Letter}, {0x48a, 0x52f, Kind::Letter},
  {0x531, 0x556, Kind::Letter}, {0x559, 0x559, Kind::Letter},
  {0x560, 0x588, Kind::Letter}, {0x5d0, 0x5ea, Kind::Letter},
  {0x5ef, 0x5f2, Kind::Letter}, {0x620, 0x64a, Kind::Letter},
  {0x660, 0x669, Kind::Number}, {0x66e, 0x66f, Kind::Letter},
  {0x671, 0x6d3, Kind::Letter}, {0x6d5, 0x6d5, Kind::Letter},
  {0x6e5, 0x6e6, Kind::Letter}, {0x6ee, 0x6ef, Kind::Letter},
  {0x6f0, 0x6f9, Kind::Number}, {0x6fa, 0x6fc, Kind::Letter},
  {0x6ff, 0x6ff, Kind::Letter}, {0x710, 0x710, Kind::Letter},
  {0x712, 0x72f, Kind::Letter}, {0x74d, 0x7a5, Kind::Letter},
  {0x7b1, 0x7b1, Kind::Letter}, {0x7c0, 0x7c9, Kind::Number},
  {0x7ca, 0x7ea, Kind::Letter}, {0x7f4, 0x7f5, Kind::Letter},
  {0x7fa, 0x7fa, Kind::Letter}, {0x800, 0x815, Kind::Letter},
  {0x81a, 0x81a, Kind::Letter}, {0x824, 0x824, Kind::Letter},
  {0x828, 0x828, Kind::Letter}, {0x840, 0x858, Kind::Letter},
  {0x860, 0x86a, Kind::Letter}, {0x870, 0x887, Kind::Letter},
  {0x889, 0x88f, Kind::Letter}, {0x8a0, 0x8c9, Kind::Letter},
  {0x904, 0x939, Kind::Letter}, {0x93d, 0x93d, Kind::Letter},
  {0x950, 0x950, Kind::Letter}, {0x958, 0x961, Kind::Letter},
  {0x966, 0x96f, Kind::Number}, {0x971, 0x980, Kind::Letter},
  {0x985, 0x98c, Kind::Letter}, {0x98f, 0x990, Kind::Letter},
  {0x993, 0x9a8, Kind::Letter}, {0x9aa, 0x9b0, Kind::Letter},
  {0x9b2, 0x9b2, Kind::Letter}, {0x9b6, 0x9b9, Kind::Letter},
  {0x9bd, 0x9bd, Kind::Letter}, {0x9ce, 0x9ce, Kind::Letter},
  {0x9dc, 0x9dd, Kind::Letter}, {0x9df, 0x9e1, Kind::Letter},
  {0x9e6, 0x9ef, Kind::Number}, {0x9f0, 0x9f1, Kind::Letter},
  {0x9f4, 0x9f9, Kind::Number}, {0x9fc, 0x9fc, Kind::Letter},
  {0xa05, 0xa0a, Kind::Letter}, {0xa0f, 0xa10, Kind::Letter},
  {0xa13, 0xa28, Kind::Letter}, {0xa2a, 0xa30, Kind::Letter},
  {0xa32, 0xa33, Kind::Letter}, {0xa35, 0xa36, Kind::Letter},
  {0xa38, 0xa39, Kind::Letter}, {0xa59, 0xa5c, Kind::Letter},
  {0xa5e, 0xa5e, Kind::Letter}, {0xa66, 0xa6f, Kind::Number},
  {0xa72, 0xa74, Kind::Letter}, {0xa85, 0xa8d, Kind::Letter},
  {0xa8f, 0xa91, Kind::Letter}, {0xa93, 0xaa8, Kind::Letter},
  {0xaaa, 0xab0, Kind::Letter}, {0xab2, 0xab3, Kind::Letter},
  {0xab5, 0xab9, Kind::Letter}, {0xabd, 0xabd, Kind::Letter},
  {0xad0, 0xad0, Kind::Letter}, {0xae0, 0xae1, Kind::Letter},
  {0xae6, 0xaef, Kind::Number}, {0xaf9, 0xaf9, Kind::Letter},
  {0xb05, 0xb0c, Kind::Letter}, {0xb0f, 0xb10, Kind::Letter},
  {0xb13, 0xb28, Kind::Letter}, {0xb2a, 0xb30, Kind::Letter},
  {0xb32, 0xb33, Kind::Letter}, {0xb35, 0xb39, Kind::Letter},
  {0xb3d, 0xb3d, Kind::Letter}, {0xb5c, 0xb5d, Kind::Letter},
  {0xb5f, 0xb61, Kind::Letter}, {0xb66, 0xb6f, Kind::Number},
  {0xb71, 0xb71, Kind::Letter}, {0xb72, 0xb77, Kind::Number},
  {0xb83, 0xb83, Kind::Letter}, {0xb85, 0xb8a, Kind::Letter},
  {0xb8e, 0xb90, Kind::Letter}, {0xb92, 0xb95, Kind::Letter},
  {0xb99, 0xb9a, Kind::Letter}, {0xb9c, 0xb9c, Kind::Letter},
  {0xb9e, 0xb9f, Kind::Letter}, {0xba3, 0xba4, Kind::Letter},
  {0xba8, 0xbaa, Kind::Letter}, {0xbae, 0xbb9, Kind::Letter},
  {0xbd0, 0xbd0, Kind::Letter}, {0xbe6, 0xbf2, Kind::Number},
  {0xc05, 0xc0c, Kind::Letter}, {0xc0e, 0xc10, Kind::Letter},
  {0xc12, 0xc28, Kind::Letter}, {0xc2a, 0xc39, Kind::Letter},
  {0xc3d, 0xc3d, Kind::Letter}, {0xc58, 0xc5a, Kind::Letter},
  {0xc5c, 0xc5d, Kind::Letter}, {0xc60, 0xc61, Kind::Letter},
  {0xc66, 0xc6f, Kind::Number}, {0xc78, 0xc7e, Kind::Number},
  {0xc80, 0xc80, Kind::Letter}, {0xc85, 0xc8c, Kind::Letter},
  {0xc8e, 0xc90, Kind::Letter}, {0xc92, 0xca8, Kind::Letter},
  {0xcaa, 0xcb3, Kind::Letter}, {0xcb5, 0xcb9, Kind::Letter},
  {0xcbd, 0xcbd, Kind::Letter}, {0xcdc, 0xcde, Kind::Letter},
  {0xce0, 0xce1, Kind::Letter}, {0xce6, 0xcef, Kind::Number},
  {0xcf1, 0xcf2, Kind::Letter}, {0xd04, 0xd0c, Kind::Letter},
  {0xd0e, 0xd10, Kind::Letter}, {0xd12, 0xd3a, Kind::Letter},
  {0xd3d, 0xd3d, Kind::Letter}, {0xd4e, 0xd4e, Kind::Letter},
  {0xd54, 0xd56, Kind::Letter}, {0xd58, 0xd5e, Kind::Number},
  {0xd5f, 0xd61, Kind::Letter}, {0xd66, 0xd78, Kind::Number},
  {0xd7a, 0xd7f, Kind::Letter}, {0xd85, 0xd96, Kind::Letter},
  {0xd9a, 0xdb1, Kind::Letter}, {0xdb3, 0xdbb, Kind::Letter},
  {0xdbd, 0xdbd, Kind::Letter}, {0xdc0, 0xdc6, Kind::Letter},
  {0xde6, 0xdef, Kind::Number}, {0xe01, 0xe30, Kind::Letter},
  {0xe32, 0xe33, Kind::Letter}, {0xe40, 0xe46, Kind::Letter},
  {0xe50, 0xe59, Kind::Number}, {0xe81, 0xe82, Kind::Letter},
  {0xe84, 0xe84, Kind::Letter}, {0xe86, 0xe8a, Kind::Letter},
  {0xe8c, 0xea3, Kind::Letter}, {0xea5, 0xea5, Kind::Letter},
  {0xea7, 0xeb0, Kind::Letter}, {0xeb2, 0xeb3, Kind::Letter},
  {0xebd, 0xebd, Kind::Letter}, {0xec0, 0xec4, Kind::Letter},
  {0xec6, 0xec6, Kind::Letter}, {0xed0, 0xed9, Kind::Number},
  {0xedc, 0xedf, Kind::Letter}, {0xf00, 0xf00, Kind::Letter},
  {0xf20, 0xf33, Kind::Number}, {0xf40, 0xf47, Kind::Letter},
  {0xf49, 0xf6c, Kind::Letter}, {0xf88, 0xf8c, Kind::Letter},
  {0x1000, 0x102a, Kind::Letter}, {0x103f, 0x103f, Kind::Letter},
  {0x1040, 0x1049, Kind::Number}, {0x1050, 0x1055, Kind::Letter},
  {0x105a, 0x105d, Kind::Letter}, {0x1061, 0x1061, Kind::Letter},
  {0x1065, 0x1066, Kind::Letter}, {0x106e, 0x1070, Kind::Letter},
  {0x1075, 0x1081, Kind::Letter}, {0x108e, 0x108e, Kind::Letter},
  {0x1090, 0x1099, Kind::Number}, {0x10a0, 0x10c5, Kind::Letter},
  {0x10c7, 0x10c7, Kind::Letter}, {0x10cd, 0x10cd, Kind::Letter},
  {0x10d0, 0x10fa, Kind::Letter}, {0x10fc, 0x1248, Kind::Letter},
  {0x124a, 0x124d, Kind::Letter}, {0x1250, 0x1256, Kind::Letter},
  {0x1258, 0x1258, Kind::Letter}, {0x125a, 0x125d, Kind::Letter},
  {0x1260, 0x1288, Kind::Letter}, {0x128a, 0x128d, Kind::Letter},
  {0x1290, 0x12b0, Kind::Letter}, {0x12b2, 0x12b5, Kind::Letter},
  {0x12b8, 0x12be, Kind::Letter}, {0x12c0, 0x12c0, Kind::Letter},
  {0x12c2, 0x12c5, Kind::Letter}, {0x12c8, 0x12d6, Kind::Letter},
  {0x12d8, 0x1310, Kind::Letter}, {0x1312, 0x1315, Kind::Letter},
  {0x1318, 0x135a, Kind::Letter}, {0x1369, 0x137c, Kind::Number},
  {0x1380, 0x138f, Kind::Letter}, {0x13a0, 0x13f5, Kind::Letter},
  {0x13f8, 0x13fd, Kind::Letter}, {0x1401, 0x166c, Kind::Letter},
  {0x166f, 0x167f, Kind::Letter}, {0x1681, 0x169a, Kind::Letter},
  {0x16a0, 0x16ea, Kind::Letter}, {0x16ee, 0x16f0, Kind::Number},
  {0x16f1, 0x16f8, Kind::Letter}, {0x1700, 0x1711, Kind::Letter},
  {0x171f, 0x1731, Kind::Letter}, {0x1740, 0x1751, Kind::Letter},
  {0x1760, 0x176c, Kind::Letter}, {0x176e, 0x1770, Kind::Letter},
  {0x1780, 0x17b3, Kind::Letter}, {0x17d7, 0x17d7, Kind::Letter},
  {0x17dc, 0x17dc, Kind::Letter}, {0x17e0, 0x17e9, Kind::Number},
  {0x17f0, 0x17f9, Kind::Number}, {0x1810, 0x1819, Kind::Number},
  {0x1820, 0x1878, Kind::Letter}, {0x1880, 0x1884, Kind::Letter},
  {0x1887, 0x18a8, Kind::Letter}, {0x18aa, 0x18aa, Kind::Letter},
  {0x18b0, 0x18f5, Kind::Letter}, {0x1900, 0x191e, Kind::Letter},
  {0x1946, 0x194f, Kind::Number}, {0x1950, 0x196d, Kind::Letter},
  {0x1970, 0x1974, Kind::Letter}, {0x1980, 0x19ab, Kind::Letter},
  {0x19b0, 0x19c9, Kind::Letter}, {0x19d0, 0x19da, Kind::Number},
  {0x1a00, 0x1a16, Kind::Letter}, {0x1a20, 0x1a54, Kind::Letter},
  {0x1a80, 0x1a89, Kind::Number}, {0x1a90, 0x1a99, Kind::Number},
  {0x1aa7, 0x1aa7, Kind::Letter}, {0x1b05, 0x1b33, Kind::Letter},
  {0x1b45, 0x1b4c, Kind::Letter}, {0x1b50, 0x1b59, Kind::Number},
  {0x1b83, 0x1ba0, Kind::Letter}, {0x1bae, 0x1baf, Kind::Letter},
  {0x1bb0, 0x1bb9, Kind::Number}, {0x1bba, 0x1be5, Kind::Letter},
  {0x1c00, 0x1c23, Kind::Letter}, {0x1c40, 0x1c49, Kind::Number},
  {0x1c4d, 0x1c4f, Kind::Letter}, {0x1c50, 0x1c59, Kind::Number},
  {0x1c5a, 0x1c7d, Kind::Letter}, {0x1c80, 0x1c8a, Kind::Letter},
  {0x1c90, 0x1cba, Kind::Letter}, {0x1cbd, 0x1cbf, Kind::Letter},
  {0x1ce9, 0x1cec, Kind::Letter}, {0x1cee, 0x1cf3, Kind::Letter},
  {0x1cf5, 0x1cf6, Kind::Letter}, {0x1cfa, 0x1cfa, Kind::Letter},
  {0x1d00, 0x1dbf, Kind::Letter}, {0x1e00, 0x1f15, Kind::Letter},
  {0x1f18, 0x1f1d, Kind::Letter}, {0x1f20, 0x1f45, Kind::Letter},
  {0x1f48, 0x1f4d, Kind::Letter}, {0x1f50, 0x1f57, Kind::Letter},
  {0x1f59, 0x1f59, Kind::Letter}, {0x1f5b, 0x1f5b, Kind::Letter},
  {0x1f5d, 0x1f5d, Kind::Letter}, {0x1f5f, 0x1f7d, Kind::Letter},
  {0x1f80, 0x1fb4, Kind::Letter}, {0x1fb6, 0x1fbc, Kind::Letter},
  {0x1fbe, 0x1fbe, Kind::Letter}, {0x1fc2, 0x1fc4, Kind::Letter},
  {0x1fc6, 0x1fcc, Kind::Letter}, {0x1fd0, 0x1fd3, Kind::Letter},
  {0x1fd6, 0x1fdb, Kind::Letter}, {0x1fe0, 0x1fec, Kind::Letter},
  {0x1ff2, 0x1ff4, Kind::Letter}, {0x1ff6, 0x1ffc, Kind::Letter},
  {0x2070, 0x2070, Kind::Number}, {0x2071, 0x2071, Kind::Letter},
  {0x2074, 0x2079, Kind::Number}, {0x207f, 0x207f, Kind::Letter},
  {0x2080, 0x2089, Kind::Number}, {0x2090, 0x209c, Kind::Letter},
  {0x2102, 0x2102, Kind::Letter}, {0x2107, 0x2107, Kind::Letter},
  {0x210a, 0x2113, Kind::Letter}, {0x2115, 0x2115, Kind::Letter},
  {0x2119, 0x211d, Kind::Letter}, {0x2124, 0x2124, Kind::Letter},
  {0x2126, 0x2126, Kind::Letter}, {0x2128, 0x2128, Kind::Letter},
  {0x212a, 0x212d, Kind::Letter}, {0x212f, 0x2139, Kind::Letter},
  {0x213c, 0x213f, Kind::Letter}, {0x2145, 0x2149, Kind::Letter},
  {0x214e, 0x214e, Kind::Letter}, {0x2150, 0x2182, Kind::Number},
  {0x2183, 0x2184, Kind::Letter}, {0x2185, 0x2189, Kind::Number},
  {0x2460, 0x249b, Kind::Number}, {0x24ea, 0x24ff, Kind::Number},
  {0x2776, 0x2793, Kind::Number}, {0x2c00, 0x2ce4, Kind::Letter},
  {0x2ceb, 0x2cee, Kind::Letter}, {0x2cf2, 0x2cf3, Kind::Letter},
  {0x2cfd, 0x2cfd, Kind::Number}, {0x2d00, 0x2d25, Kind::Letter},
  {0x2d27, 0x2d27, Kind::Letter}, {0x2d2d, 0x2d2d, Kind::Letter},
  {0x2d30, 0x2d67, Kind::Letter}, {0x2d6f, 0x2d6f, Kind::Letter},
  {0x2d80, 0x2d96, Kind::Letter}, {0x2da0, 0x2da6, Kind::Letter},
  {0x2da8, 0x2dae, Kind::Letter}, {0x2db0, 0x2db6, Kind::Letter},
  {0x2db8, 0x2dbe, Kind::Letter}, {0x2dc0, 0x2dc6, Kind::Letter},
  {0x2dc8, 0x2dce, Kind::Letter}, {0x2dd0, 0x2dd6, Kind::Letter},
  {0x2dd8, 0x2dde, Kind::Letter}, {0x2e2f, 0x2e2f, Kind::Letter},
  {0x3005, 0x3006, Kind::Letter}, {0x3007, 0x3007, Kind::Number},
  {0x3021, 0x3029, Kind::Number}, {0x3031, 0x3035, Kind::Letter},
  {0x3038, 0x303a, Kind::Number}, {0x303b, 0x303c, Kind::Letter},
  {0x3041, 0x3096, Kind::Letter}, {0x309d, 0x309f, Kind::Letter},
  {0x30a1, 0x30fa, Kind::Letter}, {0x30fc, 0x30ff, Kind::Letter},
  {0x3105, 0x312f, Kind::Letter}, {0x3131, 0x318e, Kind::Letter},
  {0x3192, 0x3195, Kind::Number}, {0x31a0, 0x31bf, Kind::Letter},
  {0x31f0, 0x31ff, Kind::Letter}, {0x3220, 0x3229, Kind::Number},
  {0x3248, 0x324f, Kind::Number}, {0x3251, 0x325f, Kind::Number},
  {0x3280, 0x3289, Kind::Number}, {0x32b1, 0x32bf, Kind::Number},
  {0x3400, 0x4dbf, Kind::Letter}, {0x4e00, 0xa48c, Kind::Letter},
  {0xa4d0, 0xa4fd, Kind::Letter}, {0xa500, 0xa60c, Kind::Letter},
  {0xa610, 0xa61f, Kind::Letter}, {0xa620, 0xa629, Kind::Number},
  {0xa62a, 0xa62b, Kind::Letter}, {0xa640, 0xa66e, Kind::Letter},
  {0xa67f, 0xa69d, Kind::Letter}, {0xa6a0, 0xa6e5, Kind::Letter},
  {0xa6e6, 0xa6ef, Kind::Number}, {0xa717, 0xa71f, Kind::Letter},
  {0xa722, 0xa788, Kind::Letter}, {0xa78b, 0xa7dc, Kind::Letter},
  {0xa7f1, 0xa801, Kind::Letter}, {0xa803, 0xa805, Kind::Letter},
  {0xa807, 0xa80a, Kind::Letter}, {0xa80c, 0xa822, Kind::Letter},
  {0xa830, 0xa835, Kind::Number}, {0xa840, 0xa873, Kind::Letter},
  {0xa882, 0xa8b3, Kind::Letter}, {0xa8d0, 0xa8d9, Kind::Number},
  {0xa8f2, 0xa8f7, Kind::Letter}, {0xa8fb, 0xa8fb, Kind::Letter},
  {0xa8fd, 0xa8fe, Kind::Letter}, {0xa900, 0xa909, Kind::Number},
  {0xa90a, 0xa925, Kind::Letter}, {0xa930, 0xa946, Kind::Letter},
  {0xa960, 0xa97c, Kind::Letter}, {0xa984, 0xa9b2, Kind::Letter},
  {0xa9cf, 0xa9cf, Kind::Letter}, {0xa9d0, 0xa9d9, Kind::Number},
  {0xa9e0, 0xa9e4, Kind::Letter}, {0xa9e6, 0xa9ef, Kind::Letter},
  {0xa9f0, 0xa9f9, Kind::Number}, {0xa9fa, 0xa9fe, Kind::Letter},
  {0xaa00, 0xaa28, Kind::Letter}, {0xaa40, 0xaa42, Kind::Letter},
  {0xaa44, 0xaa4b, Kind::Letter}, {0xaa50, 0xaa59, Kind::Number},
  {0xaa60, 0xaa76, Kind::Letter}, {0xaa7a, 0xaa7a, Kind::Letter},
  {0xaa7e, 0xaaaf, Kind::Letter}, {0xaab1, 0xaab1, Kind::Letter},
  {0xaab5, 0xaab6, Kind::Letter}, {0xaab9, 0xaabd, Kind::Letter},
  {0xaac0, 0xaac0, Kind::Letter}, {0xaac2, 0xaac2, Kind::Letter},
  {0xaadb, 0xaadd, Kind::Letter}, {0xaae0, 0xaaea, Kind::Letter},
  {0xaaf2, 0xaaf4, Kind::Letter}, {0xab01, 0xab06, Kind::Letter},
  {0xab09, 0xab0e, Kind::Letter}, {0xab11, 0xab16, Kind::Letter},
  {0xab20, 0xab26, Kind::Letter}, {0xab28, 0xab2e, Kind::Letter},
  {0xab30, 0xab5a, Kind::Letter}, {0xab5c, 0xab69, Kind::Letter},
  {0xab70, 0xabe2, Kind::Letter}, {0xabf0, 0xabf9, Kind::Number},
  {0xac00, 0xd7a3, Kind::Letter}, {0xd7b0, 0xd7c6, Kind::Letter},
  {0xd7cb, 0xd7fb, Kind::Letter}, {0xf900, 0xfa6d, Kind::Letter},
  {0xfa70, 0xfad9, Kind::Letter}, {0xfb00, 0xfb06, Kind::Letter},
  {0xfb13, 0xfb17, Kind::Letter}, {0xfb1d, 0xfb1d, Kind::Letter},
  {0xfb1f, 0xfb28, Kind::Letter}, {0xfb2a, 0xfb36, Kind::Letter},
  {0xfb38, 0xfb3c, Kind::Letter}, {0xfb3e, 0xfb3e, Kind::Letter},
  {0xfb40, 0xfb41, Kind::Letter}, {0xfb43, 0xfb44, Kind::Letter},
  {0xfb46, 0xfbb1, Kind::Letter}, {0xfbd3, 0xfd3d, Kind::Letter},
  {0xfd50, 0xfd8f, Kind::Letter}, {0xfd92, 0xfdc7, Kind::Letter},
  {0xfdf0, 0xfdfb, Kind::Letter}, {0xfe70, 0xfe74, Kind::Letter},
  {0xfe76, 0xfefc, Kind::Letter}, {0xff10, 0xff19, Kind::Number},
  {0xff21, 0xff3a, Kind::Letter}, {0xff41, 0xff5a, Kind::Letter},
  {0xff66, 0xffbe, Kind::Letter}, {0xffc2, 0xffc7, Kind::Letter},
  {0xffca, 0xffcf, Kind::Letter}, {0xffd2, 0xffd7, Kind::Letter},
  {0xffda, 0xffdc, Kind::Letter}, {0x10000, 0x1000b, Kind::Letter},
  {0x1000d, 0x10026, Kind::Letter}, {0x10028, 0x1003a, Kind::Letter},
  {0x1003c, 0x1003d, Kind::Letter}, {0x1003f, 0x1004d, Kind::Letter},
  {0x10050, 0x1005d, Kind::Letter}, {0x10080, 0x100fa, Kind::Letter},
  {0x10107, 0x10133, Kind::Number}, {0x10140, 0x10178, Kind::Number},
  {0x1018a, 0x1018b, Kind::Number}, {0x10280, 0x1029c, Kind::Letter},
  {0x102a0, 0x102d0, Kind::Letter}, {0x102e1, 0x102fb, Kind::Number},
  {0x10300, 0x1031f, Kind::Letter}, {0x10320, 0x10323, Kind::Number},
  {0x1032d, 0x10340, Kind::Letter}, {0x10341, 0x10341, Kind::Number},
  {0x10342, 0x10349, Kind::Letter}, {0x1034a, 0x1034a, Kind::Number},
  {0x10350, 0x10375, Kind::Letter}, {0x10380, 0x1039d, Kind::Letter},
  {0x103a0, 0x103c3, Kind::Letter}, {0x103c8, 0x103cf, Kind::Letter},
  {0x103d1, 0x103d5, Kind::Number}, {0x10400, 0x1049d, Kind::Letter},
  {0x104a0, 0x104a9, Kind::Number}, {0x104b0, 0x104d3, Kind::Letter},
  {0x104d8, 0x104fb, Kind::Letter}, {0x10500, 0x10527, Kind::Letter},
  {0x10530, 0x10563, Kind::Letter}, {0x10570, 0x1057a, Kind::Letter},
  {0x1057c, 0x1058a, Kind::Letter}, {0x1058c, 0x10592, Kind::Letter},
  {0x10594, 0x10595, Kind::Letter}, {0x10597, 0x105a1, Kind::Letter},
  {0x105a3, 0x105b1, Kind::Letter}, {0x105b3, 0x105b9, Kind::Letter},
  {0x105bb, 0x105bc, Kind::Letter}, {0x105c0, 0x105f3, Kind::Letter},
  {0x10600, 0x10736, Kind::Letter}, {0x10740, 0x10755, Kind::Letter},
  {0x10760, 0x10767, Kind::Letter}, {0x10780, 0x10785, Kind::Letter},
  {0x10787, 0x107b0, Kind::Letter}, {0x107b2, 0x107ba, Kind::Letter},
  {0x10800, 0x10805, Kind::Letter}, {0x10808, 0x10808, Kind::Letter},
  {0x1080a, 0x10835, Kind::Letter}, {0x10837, 0x10838, Kind::Letter},
  {0x1083c, 0x1083c, Kind::Letter}, {0x1083f, 0x10855, Kind::Letter},
  {0x10858, 0x1085f, Kind::Number}, {0x10860, 0x10876, Kind::Letter},
  {0x10879, 0x1087f, Kind::Number}, {0x10880, 0x1089e, Kind::Letter},
  {0x108a7, 0x108af, Kind::Number}, {0x108e0, 0x108f2, Kind::Letter},
  {0x108f4, 0x108f5, Kind::Letter}, {0x108fb, 0x108ff, Kind::Number},
  {0x10900, 0x10915, Kind::Letter}, {0x10916, 0x1091b, Kind::Number},
  {0x10920, 0x10939, Kind::Letter}, {0x10940, 0x10959, Kind::Letter},
  {0x10980, 0x109b7, Kind::Letter}, {0x109bc, 0x109bd, Kind::Number},
  {0x109be, 0x109bf, Kind::Letter}, {0x109c0, 0x109cf, Kind::Number},
  {0x109d2, 0x109ff, Kind::Number}, {0x10a00, 0x10a00, Kind::Letter},
  {0x10a10, 0x10a13, Kind::Letter}, {0x10a15, 0x10a17, Kind::Letter},
  {0x10a19, 0x10a35, Kind::Letter}, {0x10a40, 0x10a48, Kind::Number},
  {0x10a60, 0x10a7c, Kind::Letter}, {0x10a7d, 0x10a7e, Kind::Number},
  {0x10a80, 0x10a9c, Kind::Letter}, {0x10a9d, 0x10a9f, Kind::Number},
  {0x10ac0, 0x10ac7, Kind::Letter}, {0x10ac9, 0x10ae4, Kind::Letter},
  {0x10aeb, 0x10aef, Kind::Number}, {0x10b00, 0x10b35, Kind::Letter},
  {0x10b40, 0x10b55, Kind::Letter}, {0x10b58, 0x10b5f, Kind::Number},
  {0x10b60, 0x10b72, Kind::Letter}, {0x10b78, 0x10b7f, Kind::Number},
  {0x10b80, 0x10b91, Kind::Letter}, {0x10ba9, 0x10baf, Kind::Number},
  {0x10c00, 0x10c48, Kind::Letter}, {0x10c80, 0x10cb2, Kind::Letter},
  {0x10cc0, 0x10cf2, Kind::Letter}, {0x10cfa, 0x10cff, Kind::Number},
  {0x10d00, 0x10d23, Kind::Letter}, {0x10d30, 0x10d39, Kind::Number},
  {0x10d40, 0x10d49, Kind::Number}, {0x10d4a, 0x10d65, Kind::Letter},
  {0x10d6f, 0x10d85, Kind::Letter}, {0x10e60, 0x10e7e, Kind::Number},
  {0x10e80, 0x10ea9, Kind::Letter}, {0x10eb0, 0x10eb1, Kind::Letter},
  {0x10ec2, 0x10ec7, Kind::Letter}, {0x10f00, 0x10f1c, Kind::Letter},
  {0x10f1d, 0x10f26, Kind::Number}, {0x10f27, 0x10f27, Kind::Letter},
  {0x10f30, 0x10f45, Kind::Letter}, {0x10f51, 0x10f54, Kind::Number},
  {0x10f70, 0x10f81, Kind::Letter}, {0x10fb0, 0x10fc4, Kind::Letter},
  {0x10fc5, 0x10fcb, Kind::Number}, {0x10fe0, 0x10ff6, Kind::Letter},
  {0x11003, 0x11037, Kind::Letter}, {0x11052, 0x1106f, Kind::Number},
  {0x11071, 0x11072, Kind::Letter}, {0x11075, 0x11075, Kind::Letter},
  {0x11083, 0x110af, Kind::Letter}, {0x110d0, 0x110e8, Kind::Letter},
  {0x110f0, 0x110f9, Kind::Number}, {0x11103, 0x11126, Kind::Letter},
  {0x11136, 0x1113f, Kind::Number}, {0x11144, 0x11144, Kind::Letter},
  {0x11147, 0x11147, Kind::Letter}, {0x11150, 0x11172, Kind::Letter},
  {0x11176, 0x11176, Kind::Letter}, {0x11183, 0x111b2, Kind::Letter},
  {0x111c1, 0x111c4, Kind::Letter}, {0x111d0, 0x111d9, Kind::Number},
  {0x111da, 0x111da, Kind::Letter}, {0x111dc, 0x111dc, Kind::Letter},
  {0x111e1, 0x111f4, Kind::Number}, {0x11200, 0x11211, Kind::Letter},
  {0x11213, 0x1122b, Kind::Letter}, {0x1123f, 0x11240, Kind::Letter},
  {0x11280, 0x11286, Kind::Letter}, {0x11288, 0x11288, Kind::Letter},
  {0x1128a, 0x1128d, Kind::Letter}, {0x1128f, 0x1129d, Kind::Letter},
  {0x1129f, 0x112a8, Kind::Letter}, {0x112b0, 0x112de, Kind::Letter},
  {0x112f0, 0x112f9, Kind::Number}, {0x11305, 0x1130c, Kind::Letter},
  {0x1130f, 0x11310, Kind::Letter}, {0x11313, 0x11328, Kind::Letter},
  {0x1132a, 0x11330, Kind::Letter}, {0x11332, 0x11333, Kind::Letter},
  {0x11335, 0x11339, Kind::Letter}, {0x1133d, 0x1133d, Kind::Letter},
  {0x11350, 0x11350, Kind::Letter}, {0x1135d, 0x11361, Kind::Letter},
  {0x11380, 0x11389, Kind::Letter}, {0x1138b, 0x1138b, Kind::Letter},
  {0x1138e, 0x1138e, Kind::Letter}, {0x11390, 0x113b5, Kind::Letter},
  {0x113b7, 0x113b7, Kind::Letter}, {0x113d1, 0x113d1, Kind::Letter},
  {0x113d3, 0x113d3, Kind::Letter}, {0x11400, 0x11434, Kind::Letter},
  {0x11447, 0x1144a, Kind::Letter}, {0x11450, 0x11459, Kind::Number},
  {0x1145f, 0x11461, Kind::Letter}, {0x11480, 0x114af, Kind::Letter},
  {0x114c4, 0x114c5, Kind::Letter}, {0x114c7, 0x114c7, Kind::Letter},
  {0x114d0, 0x114d9, Kind::Number}, {0x11580, 0x115ae, Kind::Letter},
  {0x115d8, 0x115db, Kind::Letter}, {0x11600, 0x1162f, Kind::Letter},
  {0x11644, 0x11644, Kind::Letter}, {0x11650, 0x11659, Kind::Number},
  {0x11680, 0x116aa, Kind::Letter}, {0x116b8, 0x116b8, Kind::Letter},
  {0x116c0, 0x116c9, Kind::Number}, {0x116d0, 0x116e3, Kind::Number},
  {0x11700, 0x1171a, Kind::Letter}, {0x11730, 0x1173b, Kind::Number},
  {0x11740, 0x11746, Kind::Letter}, {0x11800, 0x1182b, Kind::Letter},
  {0x118a0, 0x118df, Kind::Letter}, {0x118e0, 0x118f2, Kind::Number},
  {0x118ff, 0x11906, Kind::Letter}, {0x11909, 0x11909, Kind::Letter},
  {0x1190c, 0x11913, Kind::Letter}, {0x11915, 0x11916, Kind::Letter},
  {0x11918, 0x1192f, Kind::Letter}, {0x1193f, 0x1193f, Kind::Letter},
  {0x11941, 0x11941, Kind::Letter}, {0x11950, 0x11959, Kind::Number},
  {0x119a0, 0x119a7, Kind::Letter}, {0x119aa, 0x119d0, Kind::Letter},
  {0x119e1, 0x119e1, Kind::Letter}, {0x119e3, 0x119e3, Kind::Letter},
  {0x11a00, 0x11a00, Kind::Letter}, {0x11a0b, 0x11a32, Kind::Letter},
  {0x11a3a, 0x11a3a, Kind::Letter}, {0x11a50, 0x11a50, Kind::Letter},
  {0x11a5c, 0x11a89, Kind::Letter}, {0x11a9d, 0x11a9d, Kind::Letter},
  {0x11ab0, 0x11af8, Kind::Letter}, {0x11bc0, 0x11be0, Kind::Letter},
  {0x11bf0, 0x11bf9, Kind::Number}, {0x11c00, 0x11c08, Kind::Letter},
  {0x11c0a, 0x11c2e, Kind::Letter}, {0x11c40, 0x11c40, Kind::Letter},
  {0x11c50, 0x11c6c, Kind::Number}, {0x11c72, 0x11c8f, Kind::Letter},
  {0x11d00, 0x11d06, Kind::Letter}, {0x11d08, 0x11d09, Kind::Letter},
  {0x11d0b, 0x11d30, Kind::Letter}, {0x11d46, 0x11d46, Kind::Letter},
  {0x11d50, 0x11d59, Kind::Number}, {0x11d60, 0x11d65, Kind::Letter},
  {0x11d67, 0x11d68, Kind::Letter}, {0x11d6a, 0x11d89, Kind::Letter},
  {0x11d98, 0x11d98, Kind::Letter}, {0x11da0, 0x11da9, Kind::Number},
  {0x11db0, 0x11ddb, Kind::Letter}, {0x11de0, 0x11de9, Kind::Number},
  {0x11ee0, 0x11ef2, Kind::Letter}, {0x11f02, 0x11f02, Kind::Letter},
  {0x11f04, 0x11f10, Kind::Letter}, {0x11f12, 0x11f33, Kind::Letter},
  {0x11f50, 0x11f59, Kind::Number}, {0x11fb0, 0x11fb0, Kind::Letter},
  {0x11fc0, 0x11fd4, Kind::Number}, {0x12000, 0x12399, Kind::Letter},
  {0x12400, 0x1246e, Kind::Number}, {0x12480, 0x12543, Kind::Letter},
  {0x12f90, 0x12ff0, Kind::Letter}, {0x13000, 0x1342f, Kind::Letter},
  {0x13441, 0x13446, Kind::Letter}, {0x13460, 0x143fa, Kind::Letter},
  {0x14400, 0x14646, Kind::Letter}, {0x16100, 0x1611d, Kind::Letter},
  {0x16130, 0x16139, Kind::Number}, {0x16800, 0x16a38, Kind::Letter},
  {0x16a40, 0x16a5e, Kind::Letter}, {0x16a60, 0x16a69, Kind::Number},
  {0x16a70, 0x16abe, Kind::Letter}, {0x16ac0, 0x16ac9, Kind::Number},
  {0x16ad0, 0x16aed, Kind::Letter}, {0x16b00, 0x16b2f, Kind::Letter},
  {0x16b40, 0x16b43, Kind::Letter}, {0x16b50, 0x16b59, Kind::Number},
  {0x16b5b, 0x16b61, Kind::Number}, {0x16b63, 0x16b77, Kind::Letter},
  {0x16b7d, 0x16b8f, Kind::Letter}, {0x16d40, 0x16d6c, Kind::Letter},
  {0x16d70, 0x16d79, Kind::Number}, {0x16e40, 0x16e7f, Kind::Letter},
  {0x16e80, 0x16e96, Kind::Number}, {0x16ea0, 0x16eb8, Kind::Letter},
  {0x16ebb, 0x16ed3, Kind::Letter}, {0x16f00, 0x16f4a, Kind::Letter},
  {0x16f50, 0x16f50, Kind::Letter}, {0x16f93, 0x16f9f, Kind::Letter},
  {0x16fe0, 0x16fe1, Kind::Letter}, {0x16fe3, 0x16fe3, Kind::Letter},
  {0x16ff2, 0x16ff3, Kind::Letter}, {0x16ff4, 0x16ff6, Kind::Number},
  {0x17000, 0x18cd5, Kind::Letter}, {0x18cff, 0x18d1e, Kind::Letter},
  {0x18d80, 0x18df2, Kind::Letter}, {0x1aff0, 0x1aff3, Kind::Letter},
  {0x1aff5, 0x1affb, Kind::Letter}, {0x1affd, 0x1affe, Kind::Letter},
  {0x1b000, 0x1b122, Kind::Letter}, {0x1b132, 0x1b132, Kind::Letter},
  {0x1b150, 0x1b152, Kind::Letter}, {0x1b155, 0x1b155, Kind::Letter},
  {0x1b164, 0x1b167, Kind::Letter}, {0x1b170, 0x1b2fb, Kind::Letter},
  {0x1bc00, 0x1bc6a, Kind::Letter}, {0x1bc70, 0x1bc7c, Kind::Letter},
  {0x1bc80, 0x1bc88, Kind::Letter}, {0x1bc90, 0x1bc99, Kind::Letter},
  {0x1ccf0, 0x1ccf9, Kind::Number}, {0x1d2c0, 0x1d2d3, Kind::Number},
  {0x1d2e0, 0x1d2f3, Kind::Number}, {0x1d360, 0x1d378, Kind::Number},
  {0x1d400, 0x1d454, Kind::Letter}, {0x1d456, 0x1d49c, Kind::Letter},
  {0x1d49e, 0x1d49f, Kind::Letter}, {0x1d4a2, 0x1d4a2, Kind::Letter},
  {0x1d4a5, 0x1d4a6, Kind::Letter}, {0x1d4a9, 0x1d4ac, Kind::Letter},
  {0x1d4ae, 0x1d4b9, Kind::Letter}, {0x1d4bb, 0x1d4bb, Kind::Letter},
  {0x1d4bd, 0x1d4c3, Kind::Letter}, {0x1d4c5, 0x1d505, Kind::Letter},
  {0x1d507, 0x1d50a, Kind::Letter}, {0x1d50d, 0x1d514, Kind::Letter},
  {0x1d516, 0x1d51c, Kind::Letter}, {0x1d51e, 0x1d539, Kind::Letter},
  {0x1d53b, 0x1d53e, Kind::Letter}, {0x1d540, 0x1d544, Kind::Letter},
  {0x1d546, 0x1d546, Kind::Letter}, {0x1d54a, 0x1d550, Kind::Letter},
  {0x1d552, 0x1d6a5, Kind::Letter}, {0x1d6a8, 0x1d6c0, Kind::Letter},
  {0x1d6c2, 0x1d6da, Kind::Letter}, {0x1d6dc, 0x1d6fa, Kind::Letter},
  {0x1d6fc, 0x1d714, Kind::Letter}, {0x1d716, 0x1d734, Kind::Letter},
  {0x1d736, 0x1d74e, Kind::Letter}, {0x1d750, 0x1d76e, Kind::Letter},
  {0x1d770, 0x1d788, Kind::Letter}, {0x1d78a, 0x1d7a8, Kind::Letter},
  {0x1d7aa, 0x1d7c2, Kind::Letter}, {0x1d7c4, 0x1d7cb, Kind::Letter},
  {0x1d7ce, 0x1d7ff, Kind::Number}, {0x1df00, 0x1df1e, Kind::Letter},
  {0x1df25, 0x1df2a, Kind::Letter}, {0x1e030, 0x1e06d, Kind::Letter},
  {0x1e100, 0x1e12c, Kind::Letter}, {0x1e137, 0x1e13d, Kind::Letter},
  {0x1e140, 0x1e149, Kind::Number}, {0x1e14e, 0x1e14e, Kind::Letter},
  {0x1e290, 0x1e2ad, Kind::Letter}, {0x1e2c0, 0x1e2eb, Kind::Letter},
  {0x1e2f0, 0x1e2f9, Kind::Number}, {0x1e4d0, 0x1e4eb, Kind::Letter},
  {0x1e4f0, 0x1e4f9, Kind::Number}, {0x1e5d0, 0x1e5ed, Kind::Letter},
  {0x1e5f0, 0x1e5f0, Kind::Letter}, {0x1e5f1, 0x1e5fa, Kind::Number},
  {0x1e6c0, 0x1e6de, Kind::Letter}, {0x1e6e0, 0x1e6e2, Kind::Letter},
  {0x1e6e4, 0x1e6e5, Kind::Letter}, {0x1e6e7, 0x1e6ed, Kind::Letter},
  {0x1e6f0, 0x1e6f4, Kind::Letter}, {0x1e6fe, 0x1e6ff, Kind::Letter},
  {0x1e7e0, 0x1e7e6, Kind::Letter}, {0x1e7e8, 0x1e7eb, Kind::Letter},
  {0x1e7ed, 0x1e7ee, Kind::Letter}, {0x1e7f0, 0x1e7fe, Kind::Letter},
  {0x1e800, 0x1e8c4, Kind::Letter}, {0x1e8c7, 0x1e8cf, Kind::Number},
  {0x1e900, 0x1e943, Kind::Letter}, {0x1e94b, 0x1e94b, Kind::Letter},
  {0x1e950, 0x1e959, Kind::Number}, {0x1ec71, 0x1ecab, Kind::Number},
  {0x1ecad, 0x1ecaf, Kind::Number}, {0x1ecb1, 0x1ecb4, Kind::Number},
  {0x1ed01, 0x1ed2d, Kind::Number}, {0x1ed2f, 0x1ed3d, Kind::Number},
  {0x1ee00, 0x1ee03, Kind::Letter}, {0x1ee05, 0x1ee1f, Kind::Letter},
  {0x1ee21, 0x1ee22, Kind::Letter}, {0x1ee24, 0x1ee24, Kind::Letter},
  {0x1ee27, 0x1ee27, Kind::Letter}, {0x1ee29, 0x1ee32, Kind::Letter},
  {0x1ee34, 0x1ee37, Kind::Letter}, {0x1ee39, 0x1ee39, Kind::Letter},
  {0x1ee3b, 0x1ee3b, Kind::Letter}, {0x1ee42, 0x1ee42, Kind::Letter},
  {0x1ee47, 0x1ee47, Kind::Letter}, {0x1ee49, 0x1ee49, Kind::Letter},
  {0x1ee4b, 0x1ee4b, Kind::Letter}, {0x1ee4d, 0x1ee4f, Kind::Letter},
  {0x1ee51, 0x1ee52, Kind::Letter}, {0x1ee54, 0x1ee54, Kind::Letter},
  {0x1ee57, 0x1ee57, Kind::Letter}, {0x1ee59, 0x1ee59, Kind::Letter},
  {0x1ee5b, 0x1ee5b, Kind::Letter}, {0x1ee5d, 0x1ee5d, Kind::Letter},
  {0x1ee5f, 0x1ee5f, Kind::Letter}, {0x1ee61, 0x1ee62, Kind::Letter},
  {0x1ee64, 0x1ee64, Kind::Letter}, {0x1ee67, 0x1ee6a, Kind::Letter},
  {0x1ee6c, 0x1ee72, Kind::Letter}, {0x1ee74, 0x1ee77, Kind::Letter},
  {0x1ee79, 0x1ee7c, Kind::Letter}, {0x1ee7e, 0x1ee7e, Kind::Letter},
  {0x1ee80, 0x1ee89, Kind::Letter}, {0x1ee8b, 0x1ee9b, Kind::Letter},
  {0x1eea1, 0x1eea3, Kind::Letter}, {0x1eea5, 0x1eea9, Kind::Letter},
  {0x1eeab, 0x1eebb, Kind::Letter}, {0x1f100, 0x1f10c, Kind::Number},
  {0x1fbf0, 0x1fbf9, Kind::Number}, {0x20000, 0x2a6df, Kind::Letter},
  {0x2a700, 0x2b81d, Kind::Letter}, {0x2b820, 0x2cead, Kind::Letter},
  {0x2ceb0, 0x2ebe0, Kind::Letter}, {0x2ebf0, 0x2ee5d, Kind::Letter},
  {0x2f800, 0x2fa1d, Kind::Letter}, {0x30000, 0x3134a, Kind::Letter},
  {0x31350, 0x33479, Kind::Letter},
};

Kind Classify(char32_t cp) {
  if (cp < 0x80) {
    if ((cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z'))
      return Kind::Letter;
    if (cp >= '0' && cp <= '9')
      return Kind::Number;
    if (cp == ' ' || (cp >= '\t' && cp <= '\r'))
      return Kind::Space;
    return Kind::Other;
  }
  // The rest of Unicode White_Space, not the locale's space category.
  if (cp == 0x85 || cp == 0xa0 || cp == 0x1680 ||
      (cp >= 0x2000 && cp <= 0x200a) || cp == 0x2028 || cp == 0x2029 ||
      cp == 0x202f || cp == 0x205f || cp == 0x3000)
    return Kind::Space;
  const auto range = std::lower_bound(
      std::begin(kLetterAndNumberRanges), std::end(kLetterAndNumberRanges), cp,
      [](Range r, char32_t c) { return r.last < c; });
  return range != std::end(kLetterAndNumberRanges) && cp >= range->first
             ? range->kind
             : Kind::Other;
}

struct Character {
  char32_t value;
  std::size_t bytes;
};

Character ReadUtf8(std::string_view text, std::size_t at) {
  const auto first = static_cast<unsigned char>(text[at]);
  if (first < 0x80)
    return {first, 1};
  const Character invalid{0xfffd, 1};
  const std::size_t count = first < 0xc2 || first >= 0xf5 ? 0
                            : first < 0xe0              ? 2
                            : first < 0xf0              ? 3
                                                        : 4;
  if (count == 0 || count > text.size() - at)
    return invalid;
  char32_t cp = first & (0x7f >> count);
  for (std::size_t i = 1; i < count; ++i) {
    const auto next = static_cast<unsigned char>(text[at + i]);
    if ((next & 0xc0) != 0x80)
      return invalid;
    cp = (cp << 6) | (next & 0x3f);
  }
  if ((count == 3 && cp < 0x800) || (count == 4 && cp < 0x10000) ||
      (cp >= 0xd800 && cp <= 0xdfff) || cp > 0x10ffff)
    return invalid;
  return {cp, count};
}

// GPT-2 ByteLevel split (no prefix added), in regex alternative order:
// 's|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+
std::size_t PieceEnd(std::string_view text, std::size_t at) {
  if (text[at] == '\'') {
    constexpr std::string_view contractions[]{"'s", "'t", "'re", "'ve",
                                               "'m", "'ll", "'d"};
    for (const auto suffix : contractions)
      if (text.substr(at).starts_with(suffix))
        return at + suffix.size();
  }

  // The optional prefix in the first three run alternatives is an ASCII
  // space only, and cannot consume a space without a non-whitespace run.
  const auto run = at + (text[at] == ' ' && at + 1 < text.size());
  const auto ch = ReadUtf8(text, run);
  const auto kind = Classify(ch.value);
  if (kind != Kind::Space) {
    std::size_t end = run + ch.bytes;
    while (end < text.size()) {
      const auto next = ReadUtf8(text, end);
      if (Classify(next.value) != kind)
        break;
      end += next.bytes;
    }
    return end;
  }

  std::size_t last = run;
  std::size_t end = run + ch.bytes;
  while (end < text.size()) {
    const auto next = ReadUtf8(text, end);
    if (Classify(next.value) != Kind::Space)
      break;
    last = end;
    end += next.bytes;
  }
  // Before non-whitespace, the negative lookahead backtracks one whitespace
  // character, unless there was only one and the final alternative wins.
  return end < text.size() && last > at ? last : end;
}

constexpr auto MakeByteDecoder() {
  // GPT-2 kept printable Latin-1 bytes except space/NBSP/soft hyphen, and
  // assigned all remaining bytes consecutive code points starting at U+0100.
  std::array<int, 324> bytes;
  bytes.fill(-1);
  std::size_t next = 256;
  for (int b = 0; b < 256; ++b) {
    const bool keep = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || b >= 174;
    bytes[keep ? static_cast<std::size_t>(b) : next++] = b;
  }
  return bytes;
}

constexpr auto kByteDecoder = MakeByteDecoder();

constexpr std::uint64_t PairKey(std::uint32_t left, std::uint32_t right) {
  return (std::uint64_t{left} << 32) | right;
}

bool ControlSpelling(std::string_view token) {
  return token.size() >= 4 && token.starts_with("<|") && token.ends_with("|>");
}

std::runtime_error AssetError(const std::filesystem::path& path,
                              std::string_view detail) {
  return std::runtime_error(path.string() + ": " + std::string(detail));
}

gufo::json::Value ReadJson(const std::filesystem::path& path) {
  std::ifstream file(path, std::ios::binary | std::ios::ate);
  const auto size = file.tellg();
  if (size < 0)
    throw AssetError(path, "cannot open tokenizer asset");
  std::string content(static_cast<std::size_t>(size), '\0');
  if (!file.seekg(0) || !file.read(content.data(), size))
    throw AssetError(path, "cannot read tokenizer asset");
  return gufo::json::parse(content);
}

}  // namespace

bool Tokenizer::MatchesTokenizerJson(const std::filesystem::path& path) const {
  const auto root = ReadJson(path);
  const auto* model = root.find("model");
  const auto* vocab = model ? model->find("vocab") : nullptr;
  const auto* added = root.find("added_tokens");
  if (!vocab || !vocab->is_object() || !added || !added->is_array())
    throw AssetError(path, "expected a tokenizer vocabulary and added tokens");
  const auto largest = std::ranges::max_element(ids_, {}, [](const auto& entry) { return entry.second; });
  std::vector<bool> seen(largest == ids_.end() ? 0 : std::size_t(largest->second) + 1);
  std::size_t matches = 0;
  const auto match = [&](std::string_view name, const gufo::json::Value& value) {
    const auto id = TokenId(name);
    if (!id || *id >= seen.size() || value.as_size() != *id) return false;
    if (!seen[*id]) {
      seen[*id] = true;
      ++matches;
    }
    return true;
  };
  for (const auto& [name, value] : vocab->members())
    if (!match(name, value)) return false;
  for (const auto& row : added->items()) {
    const auto* content = row.find("content");
    const auto* id = row.find("id");
    if (!content || !content->is_string() || !id || !match(content->str(), *id)) return false;
  }
  return matches == ids_.size();
}

Tokenizer::Tokenizer(const std::filesystem::path& vocab,
                     const std::filesystem::path& merges, std::size_t vocab_size) {
  if (vocab_size != 51865 && vocab_size != 51866)
    throw std::invalid_argument("unsupported Whisper vocabulary size");
  byte_ids_.fill(kNoToken);
  std::vector<bool> seen(vocab_size);
  const auto load = [&](const std::filesystem::path& path, const std::string& token,
                        const gufo::json::Value& number, bool added) {
    const auto id = number.as_size(vocab_size);
    // The official base vocabulary contains an empty, non-emitting entry.
    if ((added && token.empty()) || id >= vocab_size)
      throw AssetError(path, "invalid tokenizer vocabulary entry");
    const auto [entry, inserted] = ids_.try_emplace(token, id);
    if (!inserted || seen[id]) {
      // A combined vocabulary can include the same controls as a sidecar.
      if (added && ControlSpelling(token) && !inserted && entry->second == id)
        return;
      throw AssetError(path, "duplicate tokenizer token or ID");
    }
    seen[id] = true;
    if (added || ControlSpelling(token))
      return;

    if (id >= decoded_.size())
      decoded_.resize(id + 1);
    auto& raw = decoded_[id];
    for (std::size_t at = 0; at < token.size();) {
      const auto ch = ReadUtf8(token, at);
      if (ch.value >= kByteDecoder.size() || kByteDecoder[ch.value] < 0)
        throw AssetError(path, "invalid GPT-2 byte symbol in vocabulary");
      raw += static_cast<char>(kByteDecoder[ch.value]);
      at += ch.bytes;
    }
    if (raw.size() == 1)
      byte_ids_[static_cast<unsigned char>(raw.front())] = static_cast<std::uint32_t>(id);
  };

  {
    const auto root = ReadJson(vocab);
    if (!root.is_object() || root.empty() || root.size() > vocab_size)
      throw AssetError(vocab, "expected a Whisper vocabulary object");
    ids_.reserve(vocab_size);
    decoded_.resize(root.size());
    for (const auto& [token, id] : root.members())
      load(vocab, token, id, false);
    if (std::ranges::find(byte_ids_, kNoToken) != byte_ids_.end())
      throw AssetError(vocab, "incomplete GPT-2 byte vocabulary");
  }

  {
    std::ifstream file(merges, std::ios::binary);
    if (!file)
      throw AssetError(merges, "cannot open tokenizer merges");
    std::uint32_t rank = 0;
    for (std::string line; std::getline(file, line);) {
      if (line.ends_with('\r'))
        line.pop_back();
      if (line.empty() || line.starts_with("#version:"))
        continue;
      const auto space = line.find(' ');
      if (space == std::string::npos)
        throw AssetError(merges, "expected a pair of BPE symbols");
      const auto left = TokenId(std::string_view(line).substr(0, space));
      const auto right = TokenId(std::string_view(line).substr(space + 1));
      line.erase(space, 1);
      const auto merged = TokenId(line);
      const auto text_id = [&](std::optional<std::uint32_t> id) {
        return id && *id < decoded_.size() && !decoded_[*id].empty();
      };
      if (!text_id(left) || !text_id(right) || !text_id(merged))
        throw AssetError(merges, "BPE merge references a missing vocabulary entry");
      if (!merges_.emplace(PairKey(*left, *right), Merge{rank++, *merged}).second)
        throw AssetError(merges, "duplicate BPE merge");
    }
    if (!file.eof())
      throw AssetError(merges, "cannot read tokenizer merges");
  }

  const auto directory = vocab.parent_path();
  const auto added = directory / "added_tokens.json";
  if (std::filesystem::exists(added)) {
    const auto root = ReadJson(added);
    if (!root.is_object())
      throw AssetError(added, "expected an added token object");
    for (const auto& [token, id] : root.members())
      load(added, token, id, true);
  } else {
    const auto tokenizer = directory / "tokenizer.json";
    if (std::filesystem::exists(tokenizer)) {
      const auto root = ReadJson(tokenizer);
      const auto* tokens = root.find("added_tokens");
      if (!tokens || !tokens->is_array())
        throw AssetError(tokenizer, "expected an added token array");
      for (const auto& entry : tokens->items()) {
        const auto* token = entry.find("content");
        const auto* id = entry.find("id");
        if (!token || !token->is_string() || !id)
          throw AssetError(tokenizer, "invalid added token entry");
        load(tokenizer, token->str(), *id, true);
      }
    }
  }
}

std::optional<std::uint32_t> Tokenizer::TokenId(std::string_view token) const {
  const auto it = ids_.find(token);
  return it == ids_.end() ? std::nullopt : std::optional{it->second};
}

std::string Tokenizer::Decode(std::span<const std::uint32_t> ids) const {
  std::string text;
  for (const auto id : ids)
    if (id < decoded_.size())
      text += decoded_[id];
  return text;
}

std::vector<std::uint32_t> Tokenizer::Encode(std::string_view text) const {
  struct Symbol {
    std::uint32_t id;
    std::size_t prev;
    std::size_t next;
  };
  struct Candidate {
    Merge merge;
    std::size_t left;
    std::size_t right;
    std::uint32_t left_id;
    std::uint32_t right_id;
  };
  const auto lower_priority = [](const Candidate& a, const Candidate& b) {
    return a.merge.rank != b.merge.rank ? a.merge.rank > b.merge.rank
                                       : a.left > b.left;
  };
  std::vector<std::uint32_t> ids;
  std::vector<Symbol> symbols;
  std::vector<Candidate> heap;
  for (std::size_t at = 0; at < text.size();) {
    const auto end = PieceEnd(text, at);
    const auto len = end - at;
    if (len == 1) {
      ids.push_back(byte_ids_[static_cast<unsigned char>(text[at++])]);
      continue;
    }
    symbols.clear();
    for (std::size_t i = 0; i < len; ++i)
      symbols.push_back({byte_ids_[static_cast<unsigned char>(text[at + i])],
                         i == 0 ? len : i - 1, i + 1});
    const auto enqueue = [&](std::size_t left, bool adjust_heap) {
      if (left == len)
        return;
      const auto right = symbols[left].next;
      if (right == len)
        return;
      const auto left_id = symbols[left].id;
      const auto right_id = symbols[right].id;
      const auto it = merges_.find(PairKey(left_id, right_id));
      if (it != merges_.end()) {
        heap.push_back({it->second, left, right, left_id, right_id});
        if (adjust_heap)
          std::push_heap(heap.begin(), heap.end(), lower_priority);
      }
    };
    for (std::size_t i = 0; i + 1 < len; ++i)
      enqueue(i, false);
    std::make_heap(heap.begin(), heap.end(), lower_priority);
    while (!heap.empty()) {
      std::pop_heap(heap.begin(), heap.end(), lower_priority);
      const auto candidate = heap.back();
      heap.pop_back();
      // Each merge invalidates candidates for the old pair and its neighbors.
      // Discard those lazily, and add only the two new neighboring pairs.
      auto& left = symbols[candidate.left];
      auto& right = symbols[candidate.right];
      if (left.next != candidate.right || left.id != candidate.left_id ||
          right.id != candidate.right_id)
        continue;
      left.id = candidate.merge.id;
      left.next = right.next;
      right.id = kNoToken;
      if (left.next != len)
        symbols[left.next].prev = candidate.left;
      enqueue(left.prev, true);
      enqueue(candidate.left, true);
    }
    for (std::size_t i = 0; i < len; i = symbols[i].next)
      ids.push_back(symbols[i].id);
    at = end;
  }
  return ids;
}

}  // namespace whisper_turbo
