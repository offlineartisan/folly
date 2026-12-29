/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include <folly/String.h>

#include <cctype>
#include <cerrno>
#include <cstdarg>
#include <cstring>
#include <iterator>
#include <sstream>
#include <stdexcept>

#include <glog/logging.h>

#include <folly/Portability.h>
#include <folly/ScopeGuard.h>
#include <folly/container/Array.h>

#if FOLLY_SSE_PREREQ(2, 0) || defined(_M_X64)
#include <immintrin.h>
#elif FOLLY_NEON
#include <arm_neon.h>
#endif

#if FOLLY_X64 && FOLLY_SSE_PREREQ(2, 0) && !FOLLY_AVX2 && !defined(_MSC_VER)
#include <atomic>
#include <folly/CpuId.h>
#endif

namespace folly {

static_assert(IsConvertible<float>::value);
static_assert(IsConvertible<int>::value);
static_assert(IsConvertible<bool>::value);
static_assert(IsConvertible<int>::value);
static_assert(!IsConvertible<std::vector<int>>::value);

namespace detail {

struct string_table_c_escape_make_item {
  constexpr char operator()(std::size_t index) const {
    // clang-format off
    return
        index == '"' ? '"' :
        index == '\\' ? '\\' :
        index == '?' ? '?' :
        index == '\n' ? 'n' :
        index == '\r' ? 'r' :
        index == '\t' ? 't' :
        index < 32 || index > 126 ? 'O' : // octal
        'P'; // printable
    // clang-format on
  }
};

struct string_table_c_unescape_make_item {
  constexpr char operator()(std::size_t index) const {
    // clang-format off
    return
        index == '\'' ? '\'' :
        index == '?' ? '?' :
        index == '\\' ? '\\' :
        index == '"' ? '"' :
        index == 'a' ? '\a' :
        index == 'b' ? '\b' :
        index == 'f' ? '\f' :
        index == 'n' ? '\n' :
        index == 'r' ? '\r' :
        index == 't' ? '\t' :
        index == 'v' ? '\v' :
        index >= '0' && index <= '7' ? 'O' : // octal
        index == 'x' ? 'X' : // hex
        'I'; // invalid
    // clang-format on
  }
};

struct string_table_hex_make_item {
  constexpr unsigned char operator()(std::size_t index) const {
    // clang-format off
    return static_cast<unsigned char>(
        index >= '0' && index <= '9' ? index - '0' :
        index >= 'a' && index <= 'f' ? index - 'a' + 10 :
        index >= 'A' && index <= 'F' ? index - 'A' + 10 :
        16);
    // clang-format on
  }
};

struct string_table_uri_escape_make_item {
  //  0 = passthrough
  //  1 = unused
  //  2 = safe in path (/)
  //  3 = space (replace with '+' in query)
  //  4 = always percent-encode
  constexpr unsigned char operator()(std::size_t index) const {
    // clang-format off
    return
        index >= '0' && index <= '9' ? 0 :
        index >= 'A' && index <= 'Z' ? 0 :
        index >= 'a' && index <= 'z' ? 0 :
        index == '-' ? 0 :
        index == '_' ? 0 :
        index == '.' ? 0 :
        index == '~' ? 0 :
        index == '/' ? 2 :
        index == ' ' ? 3 :
        4;
    // clang-format on
  }
};

constinit decltype(cEscapeTable) cEscapeTable =
    make_array_with<256>(string_table_c_escape_make_item{});
constinit decltype(cUnescapeTable) cUnescapeTable =
    make_array_with<256>(string_table_c_unescape_make_item{});
constinit decltype(hexTable) hexTable =
    make_array_with<256>(string_table_hex_make_item{});
constinit decltype(uriEscapeTable) uriEscapeTable =
    make_array_with<256>(string_table_uri_escape_make_item{});

} // namespace detail

static inline bool is_oddspace(char c) {
  return c == '\n' || c == '\t' || c == '\r';
}

StringPiece ltrimWhitespace(StringPiece sp) {
  // Spaces other than ' ' characters are less common but should be
  // checked.  This configuration where we loop on the ' '
  // separately from oddspaces was empirically fastest.

  while (true) {
    while (!sp.empty() && sp.front() == ' ') {
      sp.pop_front();
    }
    if (!sp.empty() && is_oddspace(sp.front())) {
      sp.pop_front();
      continue;
    }

    return sp;
  }
}

StringPiece rtrimWhitespace(StringPiece sp) {
  // Spaces other than ' ' characters are less common but should be
  // checked.  This configuration where we loop on the ' '
  // separately from oddspaces was empirically fastest.

  while (true) {
    while (!sp.empty() && sp.back() == ' ') {
      sp.pop_back();
    }
    if (!sp.empty() && is_oddspace(sp.back())) {
      sp.pop_back();
      continue;
    }

    return sp;
  }
}

namespace {

int stringAppendfImplHelper(
    char* buf, size_t bufsize, const char* format, va_list args) {
  va_list args_copy;
  va_copy(args_copy, args);
  int bytes_used = vsnprintf(buf, bufsize, format, args_copy);
  va_end(args_copy);
  return bytes_used;
}

void stringAppendfImpl(std::string& output, const char* format, va_list args) {
  // Very simple; first, try to avoid an allocation by using an inline
  // buffer.  If that fails to hold the output string, allocate one on
  // the heap, use it instead.
  //
  // It is hard to guess the proper size of this buffer; some
  // heuristics could be based on the number of format characters, or
  // static analysis of a codebase.  Or, we can just pick a number
  // that seems big enough for simple cases (say, one line of text on
  // a terminal) without being large enough to be concerning as a
  // stack variable.
  std::array<char, 128> inline_buffer;

  int bytes_used = stringAppendfImplHelper(
      inline_buffer.data(), inline_buffer.size(), format, args);
  if (bytes_used < 0) {
    throw std::runtime_error(
        to<std::string>(
            "Invalid format string; snprintf returned negative "
            "with format string: ",
            format));
  }

  if (static_cast<size_t>(bytes_used) < inline_buffer.size()) {
    output.append(inline_buffer.data(), size_t(bytes_used));
    return;
  }

  // Couldn't fit.  Heap allocate a buffer, oh well.
  const size_t buf_size = static_cast<size_t>(bytes_used) + 1;
  std::unique_ptr<char[]> heap_buffer(new char[buf_size]);
  int final_bytes_used =
      stringAppendfImplHelper(heap_buffer.get(), buf_size, format, args);
  if (final_bytes_used < 0) {
    throw std::runtime_error(
        to<std::string>(
            "Invalid format string; second snprintf returned negative "
            "with format string: ",
            format));
  }
  // The second call can take fewer bytes if, for example, we were printing a
  // string buffer with null-terminating char using a width specifier -
  // vsnprintf("%.*s", buf.size(), buf)
  CHECK(bytes_used >= final_bytes_used);

  // We don't keep the trailing '\0' in our output string
  output.append(heap_buffer.get(), size_t(final_bytes_used));
}

} // namespace

std::string stringVPrintf(const char* format, va_list ap) {
  std::string ret;
  stringAppendfImpl(ret, format, ap);
  return ret;
}

namespace {

struct PrettySuffix {
  const char* suffix;
  double val;
};

const PrettySuffix kPrettyTimeSuffixes[] = {
    {"s ", 1e0L},
    {"ms", 1e-3L},
    {"us", 1e-6L},
    {"ns", 1e-9L},
    {"ps", 1e-12L},
    {"s ", 0},
    {nullptr, 0},
};

const PrettySuffix kPrettyTimeHmsSuffixes[] = {
    {"h ", 60L * 60L},
    {"m ", 60L},
    {"s ", 1e0L},
    {"ms", 1e-3L},
    {"us", 1e-6L},
    {"ns", 1e-9L},
    {"ps", 1e-12L},
    {"s ", 0},
    {nullptr, 0},
};

const PrettySuffix kPrettyBytesMetricSuffixes[] = {
    {"EB", 1e18L},
    {"PB", 1e15L},
    {"TB", 1e12L},
    {"GB", 1e9L},
    {"MB", 1e6L},
    {"kB", 1e3L},
    {"B ", 0},
    {nullptr, 0},
};

const PrettySuffix kPrettyBytesBinarySuffixes[] = {
    {"EB", int64_t(1) << 60},
    {"PB", int64_t(1) << 50},
    {"TB", int64_t(1) << 40},
    {"GB", int64_t(1) << 30},
    {"MB", int64_t(1) << 20},
    {"kB", int64_t(1) << 10},
    {"B ", 0},
    {nullptr, 0},
};

const PrettySuffix kPrettyBytesBinaryIECSuffixes[] = {
    {"EiB", int64_t(1) << 60},
    {"PiB", int64_t(1) << 50},
    {"TiB", int64_t(1) << 40},
    {"GiB", int64_t(1) << 30},
    {"MiB", int64_t(1) << 20},
    {"KiB", int64_t(1) << 10},
    {"B  ", 0},
    {nullptr, 0},
};

const PrettySuffix kPrettyUnitsMetricSuffixes[] = {
    {"qntl", 1e18L},
    {"qdrl", 1e15L},
    {"tril", 1e12L},
    {"bil", 1e9L},
    {"M", 1e6L},
    {"k", 1e3L},
    {" ", 0},
    {nullptr, 0},
};

const PrettySuffix kPrettyUnitsBinarySuffixes[] = {
    {"E", int64_t(1) << 60},
    {"P", int64_t(1) << 50},
    {"T", int64_t(1) << 40},
    {"G", int64_t(1) << 30},
    {"M", int64_t(1) << 20},
    {"k", int64_t(1) << 10},
    {" ", 0},
    {nullptr, 0},
};

const PrettySuffix kPrettyUnitsBinaryIECSuffixes[] = {
    {"Ei", int64_t(1) << 60},
    {"Pi", int64_t(1) << 50},
    {"Ti", int64_t(1) << 40},
    {"Gi", int64_t(1) << 30},
    {"Mi", int64_t(1) << 20},
    {"Ki", int64_t(1) << 10},
    {"  ", 0},
    {nullptr, 0},
};

const PrettySuffix kPrettySISuffixes[] = {
    {"Y", 1e24L},  {"Z", 1e21L},  {"E", 1e18L},  {"P", 1e15L},  {"T", 1e12L},
    {"G", 1e9L},   {"M", 1e6L},   {"k", 1e3L},   {"h", 1e2L},   {"da", 1e1L},
    {"d", 1e-1L},  {"c", 1e-2L},  {"m", 1e-3L},  {"u", 1e-6L},  {"n", 1e-9L},
    {"p", 1e-12L}, {"f", 1e-15L}, {"a", 1e-18L}, {"z", 1e-21L}, {"y", 1e-24L},
    {" ", 0},      {nullptr, 0},
};

const PrettySuffix kPrettyBitsMetricSuffixes[] = {
    {"Eb", 1e18L},
    {"Pb", 1e15L},
    {"Tb", 1e12L},
    {"Gb", 1e9L},
    {"Mb", 1e6L},
    {"kb", 1e3L},
    {"b ", 0},
    {nullptr, 0},
};

const PrettySuffix* const kPrettySuffixes[PRETTY_NUM_TYPES] = {
    kPrettyTimeSuffixes,
    kPrettyTimeHmsSuffixes,
    kPrettyBytesMetricSuffixes,
    kPrettyBytesBinarySuffixes,
    kPrettyBytesBinaryIECSuffixes,
    kPrettyUnitsMetricSuffixes,
    kPrettyUnitsBinarySuffixes,
    kPrettyUnitsBinaryIECSuffixes,
    kPrettySISuffixes,
    kPrettyBitsMetricSuffixes,
};

// Base-unit suffixes carry trailing spaces ("s ", "B  ") so that prettyPrint
// output lines up; accept them with or without that padding.
int prettySuffixMatchLength(
    std::string_view prettyString, const PrettySuffix& suffix) {
  std::string_view padded(suffix.suffix);
  if (prettyString.starts_with(padded)) {
    return int(padded.size());
  }
  auto unpadded = padded.substr(0, padded.find_last_not_of(' ') + 1);
  if (unpadded.size() < padded.size() && prettyString.starts_with(unpadded)) {
    return int(unpadded.size());
  }
  return 0;
}

} // namespace

std::string prettyPrint(double val, PrettyType type, bool addSpace) {
  char buf[100];

  // pick the suffixes to use
  if (static_cast<size_t>(type) >= static_cast<size_t>(PRETTY_NUM_TYPES)) {
    throw_exception<std::invalid_argument>("Invalid PrettyType");
  }
  const PrettySuffix* suffixes = kPrettySuffixes[type];

  // find the first suffix we're bigger than -- then use it
  double abs_val = fabs(val);
  for (int i = 0; suffixes[i].suffix; ++i) {
    if (abs_val >= suffixes[i].val) {
      snprintf(
          buf,
          sizeof buf,
          "%.4g%s%s",
          (suffixes[i].val != 0. ? (val / suffixes[i].val) : val),
          (addSpace ? " " : ""),
          suffixes[i].suffix);
      return std::string(buf);
    }
  }

  // no suffix, we've got a tiny value -- just print it in sci-notation
  snprintf(buf, sizeof buf, "%.4g", val);
  return std::string(buf);
}

// TODO:
// 1) Benchmark & optimize
double prettyToDouble(
    std::string_view* const prettyString, const PrettyType type) {
  if (static_cast<size_t>(type) >= static_cast<size_t>(PRETTY_NUM_TYPES)) {
    throw_exception<std::invalid_argument>("Invalid PrettyType");
  }
  auto value = folly::to<double>(prettyString);
  while (!prettyString->empty() &&
         std::isspace(static_cast<unsigned char>(prettyString->front()))) {
    prettyString->remove_prefix(1); // Skipping spaces between number and suffix
  }
  const PrettySuffix* suffixes = kPrettySuffixes[type];
  int longestPrefixLen = -1;
  int bestPrefixId = -1;
  for (int j = 0; suffixes[j].suffix; ++j) {
    if (suffixes[j].suffix[0] == ' ') { // Checking for " " -> number rule.
      if (longestPrefixLen == -1) {
        longestPrefixLen = 0; // No characters to skip
        bestPrefixId = j;
      }
    } else if (int suffixLen =
                   prettySuffixMatchLength(*prettyString, suffixes[j]);
               suffixLen > 0) {
      // We are looking for a longest suffix matching prefix of the string
      // after numeric value. We need this in case suffixes have common prefix.
      if (suffixLen > longestPrefixLen) {
        longestPrefixLen = suffixLen;
        bestPrefixId = j;
      }
    }
  }
  if (bestPrefixId == -1) { // No valid suffix rule found
    throw std::invalid_argument(
        folly::to<std::string>(
            "Unable to parse suffix \"", *prettyString, "\""));
  }
  prettyString->remove_prefix(size_t(longestPrefixLen));
  return suffixes[bestPrefixId].val != 0.
      ? value * suffixes[bestPrefixId].val
      : value;
}

double prettyToDouble(std::string_view prettyString, const PrettyType type) {
  double result = prettyToDouble(&prettyString, type);
  detail::enforceWhitespace(prettyString);
  return result;
}

std::string hexDump(const void* ptr, size_t size) {
  std::ostringstream os;
  hexDump(ptr, size, std::ostream_iterator<std::string_view>(os, "\n"));
  return os.str();
}

// There are two variants of `strerror_r` function, one returns
// `int`, and another returns `char*`. Selecting proper version using
// preprocessor macros portably is extremely hard.
//
// For example, on Android function signature depends on `__USE_GNU` and
// `__ANDROID_API__` macros (https://git.io/fjBBE).
//
// So we are using C++ overloading trick: we pass a pointer of
// `strerror_r` to `invoke_strerror_r` function, and C++ compiler
// selects proper function.

[[maybe_unused]] static std::string invoke_strerror_r(
    int (*strerror_r)(int, char*, size_t), int err, char* buf, size_t buflen) {
  // Using XSI-compatible strerror_r
  int r = strerror_r(err, buf, buflen);

  // OSX/FreeBSD use EINVAL and Linux uses -1 so just check for non-zero
  if (r != 0) {
    return to<std::string>(
        "Unknown error ", err, " (strerror_r failed with error ", errno, ")");
  } else {
    return buf;
  }
}

[[maybe_unused]] static std::string invoke_strerror_r(
    char* (*strerror_r)(int, char*, size_t),
    int err,
    char* buf,
    size_t buflen) {
  // Using GNU strerror_r
  return strerror_r(err, buf, buflen);
}

std::string errnoStr(int err) {
  int savedErrno = errno;

  // Ensure that we reset errno upon exit.
  auto guard(makeGuard([&] { errno = savedErrno; }));

  char buf[1024];
  buf[0] = '\0';

  std::string result;

  // https://developer.apple.com/library/mac/documentation/Darwin/Reference/ManPages/man3/strerror_r.3.html
  // http://www.kernel.org/doc/man-pages/online/pages/man3/strerror.3.html
#if defined(_WIN32) && (defined(__MINGW32__) || defined(_MSC_VER))
  // mingw64 has no strerror_r, but Windows has strerror_s, which C11 added
  // as well. So maybe we should use this across all platforms (together
  // with strerrorlen_s). Note strerror_r and _s have swapped args.
  int r = strerror_s(buf, sizeof(buf), err);
  if (r != 0) {
    result = to<std::string>(
        "Unknown error ", err, " (strerror_r failed with error ", errno, ")");
  } else {
    result.assign(buf);
  }
#else
  // Using any strerror_r
  result.assign(invoke_strerror_r(strerror_r, err, buf, sizeof(buf)));
#endif

  return result;
}

namespace {

template <bool kToLower>
void toCaseAscii8(char& c) {
  // Branchless ASCII case toggle over all 256 byte values:
  // 'A'..'Z' (65..90) for lower, 'a'..'z' (97..122) for upper.
  // Unsigned wrapping subtraction maps the 26 target letters to [0, 25]
  // and every other byte (including 0x80..0xFF) to [26, 255].
  constexpr uint8_t kLo = kToLower ? uint8_t('A') : uint8_t('a');
  const auto u = static_cast<uint8_t>(c);
  const auto flip = static_cast<uint8_t>(static_cast<uint8_t>(u - kLo) <= 25u)
      << 5;
  c = static_cast<char>(u ^ flip);
}

template <bool kToLower>
void toCaseAscii32(uint32_t& c) {
  // SWAR 4-byte branchless ASCII case fold (see Azillion Monkeys input-rotating
  // trick): rotating by 0x25 (lower) or 0x05 (upper) places only the 26 ASCII
  // letters in [102, 127], adding 0x1a sets bit 7 exclusively for those bytes,
  // `& ~c` rejects high-bit inputs (0x80..0xFF), and `>> 2 & 0x20` extracts
  // the 0x20 case toggle bit with zero cross-lane interference.
  constexpr uint32_t kRotate =
      kToLower ? uint32_t(0x25252525UL) : uint32_t(0x05050505UL);
  uint32_t rotated = c & uint32_t(0x7f7f7f7fUL);
  rotated += kRotate;
  rotated &= uint32_t(0x7f7f7f7fUL);
  rotated += uint32_t(0x1a1a1a1aUL);
  rotated &= ~c;
  rotated >>= 2;
  rotated &= uint32_t(0x20202020UL);
  c ^= rotated;
}

template <bool kToLower>
void toCaseAscii64(uint64_t& c) {
  // 8-byte SWAR version of toCaseAscii32.
  constexpr uint64_t kRotate = kToLower
      ? uint64_t(0x2525252525252525ULL)
      : uint64_t(0x0505050505050505ULL);
  uint64_t rotated = c & uint64_t(0x7f7f7f7f7f7f7f7fULL);
  rotated += kRotate;
  rotated &= uint64_t(0x7f7f7f7f7f7f7f7fULL);
  rotated += uint64_t(0x1a1a1a1a1a1a1a1aULL);
  rotated &= ~c;
  rotated >>= 2;
  rotated &= uint64_t(0x2020202020202020ULL);
  c ^= rotated;
}

template <typename Word, typename Fn>
FOLLY_ALWAYS_INLINE void transformWord(char* p, Fn fn) {
  Word w;
  memcpy(&w, p, sizeof(w));
  fn(w);
  memcpy(p, &w, sizeof(w));
}

#if FOLLY_AVX2 || (FOLLY_X64 && FOLLY_SSE_PREREQ(2, 0) && !defined(_MSC_VER))

// Signed-bias int8 range check for x86 SSE2/AVX2 (`paddb` + `pcmpgtb`):
// Adding `kBias = int8_t(128 - kLo)` (63 for 'A'=65, 31 for 'a'=97) wraps
// the 26 ASCII letters into [128, 153] == int8 [-128, -103], which are the
// ONLY byte values strictly less than `kLimit = -102` (-128 + 26). All other
// 230 byte values (including 0x80..0xFF) land in [-102, 127]. Because bit 5
// (0x20) is 0 for 'A'..'Z' and 1 for 'a'..'z', XOR with `mask & 0x20` toggles
// case exactly. Overlapping tail loads are always issued before any store to
// the overlapped bytes, avoiding store-to-load forwarding stalls.
#if !FOLLY_AVX2
FOLLY_ALWAYS_INLINE FOLLY_TARGET_ATTRIBUTE("avx2")
#else
FOLLY_ALWAYS_INLINE
#endif
    __m256i transformVec256(
        __m256i v, __m256i kBias, __m256i kLimit, __m256i kCaseBit) {
  __m256i shifted = _mm256_add_epi8(v, kBias);
  __m256i mask = _mm256_cmpgt_epi8(kLimit, shifted);
  return _mm256_xor_si256(v, _mm256_and_si256(mask, kCaseBit));
}

template <bool kToLower>
#if !FOLLY_AVX2
FOLLY_NOINLINE FOLLY_TARGET_ATTRIBUTE("avx2")
#endif
    void toCaseAsciiAvx2(char* str, size_t length) {
  constexpr int8_t kBiasVal = kToLower ? int8_t(63) : int8_t(31);
  const __m256i kBias = _mm256_set1_epi8(kBiasVal);
  const __m256i kLimit = _mm256_set1_epi8(-102);
  const __m256i kCaseBit = _mm256_set1_epi8(0x20);

  if (length <= 64) {
    __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(str));
    __m256i v1 =
        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(str + length - 32));
    _mm256_storeu_si256(
        reinterpret_cast<__m256i*>(str),
        transformVec256(v0, kBias, kLimit, kCaseBit));
    _mm256_storeu_si256(
        reinterpret_cast<__m256i*>(str + length - 32),
        transformVec256(v1, kBias, kLimit, kCaseBit));
    return;
  }

  // Stop 32 bytes before the end so the tail vector is loaded before any store
  // can touch its bytes.
  const size_t bodyEnd = length - 32;
  size_t offset = 0;
  while (offset + 64 <= bodyEnd) {
    __m256i v0 =
        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(str + offset));
    __m256i v1 =
        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(str + offset + 32));
    _mm256_storeu_si256(
        reinterpret_cast<__m256i*>(str + offset),
        transformVec256(v0, kBias, kLimit, kCaseBit));
    _mm256_storeu_si256(
        reinterpret_cast<__m256i*>(str + offset + 32),
        transformVec256(v1, kBias, kLimit, kCaseBit));
    offset += 64;
  }
  __m256i vTail =
      _mm256_loadu_si256(reinterpret_cast<const __m256i*>(str + bodyEnd));
  if (offset < bodyEnd) {
    __m256i v0 =
        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(str + offset));
    _mm256_storeu_si256(
        reinterpret_cast<__m256i*>(str + offset),
        transformVec256(v0, kBias, kLimit, kCaseBit));
    offset += 32;
    if (offset < bodyEnd) {
      __m256i v1 =
          _mm256_loadu_si256(reinterpret_cast<const __m256i*>(str + offset));
      _mm256_storeu_si256(
          reinterpret_cast<__m256i*>(str + offset),
          transformVec256(v1, kBias, kLimit, kCaseBit));
    }
  }
  _mm256_storeu_si256(
      reinterpret_cast<__m256i*>(str + bodyEnd),
      transformVec256(vTail, kBias, kLimit, kCaseBit));
}

#endif

#if FOLLY_SSE_PREREQ(2, 0) || defined(_M_X64)

FOLLY_ALWAYS_INLINE __m128i
transformVec128(__m128i v, __m128i kBias, __m128i kLimit, __m128i kCaseBit) {
  __m128i shifted = _mm_add_epi8(v, kBias);
  __m128i mask = _mm_cmpgt_epi8(kLimit, shifted);
  return _mm_xor_si128(v, _mm_and_si128(mask, kCaseBit));
}

template <bool kToLower>
void toCaseAsciiSse2(char* str, size_t length) {
  constexpr int8_t kBiasVal = kToLower ? int8_t(63) : int8_t(31);
  const __m128i kBias = _mm_set1_epi8(kBiasVal);
  const __m128i kLimit = _mm_set1_epi8(-102);
  const __m128i kCaseBit = _mm_set1_epi8(0x20);

  if (length <= 32) {
    __m128i v0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(str));
    __m128i v1 =
        _mm_loadu_si128(reinterpret_cast<const __m128i*>(str + length - 16));
    _mm_storeu_si128(
        reinterpret_cast<__m128i*>(str),
        transformVec128(v0, kBias, kLimit, kCaseBit));
    _mm_storeu_si128(
        reinterpret_cast<__m128i*>(str + length - 16),
        transformVec128(v1, kBias, kLimit, kCaseBit));
    return;
  }

  const size_t bodyEnd = length - 16;
  size_t offset = 0;
  while (offset + 32 <= bodyEnd) {
    __m128i v0 =
        _mm_loadu_si128(reinterpret_cast<const __m128i*>(str + offset));
    __m128i v1 =
        _mm_loadu_si128(reinterpret_cast<const __m128i*>(str + offset + 16));
    _mm_storeu_si128(
        reinterpret_cast<__m128i*>(str + offset),
        transformVec128(v0, kBias, kLimit, kCaseBit));
    _mm_storeu_si128(
        reinterpret_cast<__m128i*>(str + offset + 16),
        transformVec128(v1, kBias, kLimit, kCaseBit));
    offset += 32;
  }
  __m128i vTail =
      _mm_loadu_si128(reinterpret_cast<const __m128i*>(str + bodyEnd));
  if (offset < bodyEnd) {
    __m128i v0 =
        _mm_loadu_si128(reinterpret_cast<const __m128i*>(str + offset));
    _mm_storeu_si128(
        reinterpret_cast<__m128i*>(str + offset),
        transformVec128(v0, kBias, kLimit, kCaseBit));
    offset += 16;
    if (offset < bodyEnd) {
      __m128i v1 =
          _mm_loadu_si128(reinterpret_cast<const __m128i*>(str + offset));
      _mm_storeu_si128(
          reinterpret_cast<__m128i*>(str + offset),
          transformVec128(v1, kBias, kLimit, kCaseBit));
    }
  }
  _mm_storeu_si128(
      reinterpret_cast<__m128i*>(str + bodyEnd),
      transformVec128(vTail, kBias, kLimit, kCaseBit));
}

#elif FOLLY_NEON

FOLLY_ALWAYS_INLINE uint8x16_t transformVecNeon(
    uint8x16_t v, uint8x16_t kLo, uint8x16_t kSpan, uint8x16_t kCaseBit) {
  uint8x16_t mask = vcleq_u8(vsubq_u8(v, kLo), kSpan);
  return veorq_u8(v, vandq_u8(mask, kCaseBit));
}

template <bool kToLower>
void toCaseAsciiNeon(char* str, size_t length) {
  // Unsigned wrapping subtraction `(uint8_t)(c - kLo) <= 25` matches only
  // 'A'..'Z' (lower) or 'a'..'z' (upper) over all 256 byte values.
  constexpr uint8_t kLoVal = kToLower ? uint8_t('A') : uint8_t('a');
  const uint8x16_t kLo = vdupq_n_u8(kLoVal);
  const uint8x16_t kSpan = vdupq_n_u8(25);
  const uint8x16_t kCaseBit = vdupq_n_u8(0x20);
  auto* ustr = reinterpret_cast<uint8_t*>(str);

  if (length <= 32) {
    uint8x16_t v0 = vld1q_u8(ustr);
    uint8x16_t v1 = vld1q_u8(ustr + length - 16);
    vst1q_u8(ustr, transformVecNeon(v0, kLo, kSpan, kCaseBit));
    vst1q_u8(ustr + length - 16, transformVecNeon(v1, kLo, kSpan, kCaseBit));
    return;
  }

  const size_t bodyEnd = length - 16;
  size_t offset = 0;
  while (offset + 32 <= bodyEnd) {
    uint8x16_t v0 = vld1q_u8(ustr + offset);
    uint8x16_t v1 = vld1q_u8(ustr + offset + 16);
    vst1q_u8(ustr + offset, transformVecNeon(v0, kLo, kSpan, kCaseBit));
    vst1q_u8(ustr + offset + 16, transformVecNeon(v1, kLo, kSpan, kCaseBit));
    offset += 32;
  }
  uint8x16_t vTail = vld1q_u8(ustr + bodyEnd);
  if (offset < bodyEnd) {
    uint8x16_t v0 = vld1q_u8(ustr + offset);
    vst1q_u8(ustr + offset, transformVecNeon(v0, kLo, kSpan, kCaseBit));
    offset += 16;
    if (offset < bodyEnd) {
      uint8x16_t v1 = vld1q_u8(ustr + offset);
      vst1q_u8(ustr + offset, transformVecNeon(v1, kLo, kSpan, kCaseBit));
    }
  }
  vst1q_u8(ustr + bodyEnd, transformVecNeon(vTail, kLo, kSpan, kCaseBit));
}

#endif

#if FOLLY_X64 && FOLLY_SSE_PREREQ(2, 0) && !FOLLY_AVX2 && !defined(_MSC_VER)

FOLLY_NOINLINE bool detectAvx2Slow() {
  CpuId id;
  return id.avx2() && id.avx() && id.osxsave();
}

FOLLY_ALWAYS_INLINE bool hasAvx2() {
  static std::atomic<int8_t> cached{-1};
  int8_t v = cached.load(std::memory_order_relaxed);
  if (FOLLY_UNLIKELY(v < 0)) {
    v = detectAvx2Slow() ? 1 : 0;
    cached.store(v, std::memory_order_relaxed);
  }
  return v != 0;
}

#endif

template <bool kToLower>
void toCaseAsciiImpl(char* str, size_t length) {
#if FOLLY_AVX2
  if (length >= 32) {
    toCaseAsciiAvx2<kToLower>(str, length);
    return;
  }
#elif FOLLY_X64 && FOLLY_SSE_PREREQ(2, 0) && !defined(_MSC_VER)
  if (length >= 32) {
    if (hasAvx2()) {
      toCaseAsciiAvx2<kToLower>(str, length);
      return;
    }
    toCaseAsciiSse2<kToLower>(str, length);
    return;
  }
#endif

#if FOLLY_SSE_PREREQ(2, 0) || defined(_M_X64)
  if (length >= 16) {
    toCaseAsciiSse2<kToLower>(str, length);
    return;
  }
#elif FOLLY_NEON
  if (length >= 16) {
    toCaseAsciiNeon<kToLower>(str, length);
    return;
  }
#endif

  if (length >= 8) {
    const size_t bodyEnd = length - 8;
    size_t offset = 0;
    while (offset + 8 <= bodyEnd) {
      transformWord<uint64_t>(str + offset, toCaseAscii64<kToLower>);
      offset += 8;
    }
    uint64_t wTail;
    memcpy(&wTail, str + bodyEnd, sizeof(wTail));
    if (offset < bodyEnd) {
      transformWord<uint64_t>(str + offset, toCaseAscii64<kToLower>);
    }
    toCaseAscii64<kToLower>(wTail);
    memcpy(str + bodyEnd, &wTail, sizeof(wTail));
    return;
  }

  if (length >= 4) {
    uint32_t w0;
    uint32_t w1;
    memcpy(&w0, str, sizeof(w0));
    memcpy(&w1, str + length - 4, sizeof(w1));
    toCaseAscii32<kToLower>(w0);
    toCaseAscii32<kToLower>(w1);
    memcpy(str, &w0, sizeof(w0));
    memcpy(str + length - 4, &w1, sizeof(w1));
    return;
  }

  for (size_t i = 0; i < length; ++i) {
    toCaseAscii8<kToLower>(str[i]);
  }
}

} // namespace

void toLowerAscii(char* str, size_t length) {
  toCaseAsciiImpl<true>(str, length);
}

void toUpperAscii(char* str, size_t length) {
  toCaseAsciiImpl<false>(str, length);
}

namespace detail {

size_t hexDumpLine(
    const void* ptr, size_t offset, size_t size, std::string& line) {
  static char hexValues[] = "0123456789abcdef";
  // Line layout:
  // 8: address
  // 1: space
  // (1+2)*16: hex bytes, each preceded by a space
  // 1: space separating the two halves
  // 3: "  |"
  // 16: characters
  // 1: "|"
  // Total: 78
  line.clear();
  line.reserve(78);
  const uint8_t* p = reinterpret_cast<const uint8_t*>(ptr) + offset;
  size_t n = std::min(size - offset, size_t(16));
  line.push_back(hexValues[(offset >> 28) & 0xf]);
  line.push_back(hexValues[(offset >> 24) & 0xf]);
  line.push_back(hexValues[(offset >> 20) & 0xf]);
  line.push_back(hexValues[(offset >> 16) & 0xf]);
  line.push_back(hexValues[(offset >> 12) & 0xf]);
  line.push_back(hexValues[(offset >> 8) & 0xf]);
  line.push_back(hexValues[(offset >> 4) & 0xf]);
  line.push_back(hexValues[offset & 0xf]);
  line.push_back(' ');

  for (size_t i = 0; i < n; i++) {
    if (i == 8) {
      line.push_back(' ');
    }

    line.push_back(' ');
    line.push_back(hexValues[(p[i] >> 4) & 0xf]);
    line.push_back(hexValues[p[i] & 0xf]);
  }

  // 3 spaces for each byte we're not printing, one separating the halves
  // if necessary
  line.append(3 * (16 - n) + (n <= 8), ' ');
  line.append("  |");

  for (size_t i = 0; i < n; i++) {
    char c = (p[i] >= 32 && p[i] <= 126 ? static_cast<char>(p[i]) : '.');
    line.push_back(c);
  }
  line.append(16 - n, ' ');
  line.push_back('|');
  DCHECK_EQ(line.size(), 78u);

  return n;
}

} // namespace detail

std::string stripLeftMargin(std::string s) {
  std::vector<StringPiece> pieces;
  split('\n', s, pieces);
  auto piecer = range(pieces);

  auto piece = (piecer.end() - 1);
  auto needle = std::find_if(piece->begin(), piece->end(), [](char c) {
    return c != ' ' && c != '\t';
  });
  if (needle == piece->end()) {
    (piecer.end() - 1)->clear();
  }
  piece = piecer.begin();
  needle = std::find_if(piece->begin(), piece->end(), [](char c) {
    return c != ' ' && c != '\t';
  });
  if (needle == piece->end()) {
    piecer.erase(piecer.begin(), piecer.begin() + 1);
  }

  const auto sentinel = std::numeric_limits<size_t>::max();
  auto indent = sentinel;
  size_t max_length = 0;
  for (piece = piecer.begin(); piece != piecer.end(); piece++) {
    needle = std::find_if(piece->begin(), piece->end(), [](char c) {
      return c != ' ' && c != '\t';
    });
    if (needle != piece->end()) {
      indent = std::min<size_t>(indent, size_t(needle - piece->begin()));
    } else {
      max_length = std::max<size_t>(piece->size(), max_length);
    }
  }
  indent = indent == sentinel ? max_length : indent;
  for (piece = piecer.begin(); piece != piecer.end(); piece++) {
    if (piece->size() < indent) {
      piece->clear();
    } else {
      piece->erase(piece->begin(), piece->begin() + indent);
    }
  }
  return join("\n", piecer);
}

bool SubstringConversionCode::operator==(
    const SubstringConversionCode& other) const {
  return this->code == other.code && this->substring == other.substring;
}

namespace detail {

// Template implementation that both concrete overloads delegate to
template <class DelimT>
size_t delimCountTokensImpl(DelimT delim, StringPiece sp, bool ignoreEmpty) {
  assert(sp.empty() || sp.start() != nullptr);

  const char* s = sp.start();
  const size_t strSize = sp.size();
  const size_t dSize = delimSize(delim);

  if (dSize > strSize || dSize == 0) {
    return (!ignoreEmpty || strSize > 0) ? 1 : 0;
  }

  size_t tokenCount = 0;
  size_t tokenStartPos = 0;
  size_t tokenSize = 0;

  for (size_t i = 0; i <= strSize - dSize; ++i) {
    if (atDelim(&s[i], delim)) {
      if (!ignoreEmpty || tokenSize > 0) {
        ++tokenCount;
      }
      tokenStartPos = i + dSize;
      tokenSize = 0;
      i += dSize - 1;
    } else {
      ++tokenSize;
    }
  }

  // Count the final token
  tokenSize = strSize - tokenStartPos;
  if (!ignoreEmpty || tokenSize > 0) {
    ++tokenCount;
  }

  return tokenCount;
}

// Concrete overloads that delegate to the template implementation
size_t delimCountTokens(char delim, StringPiece sp, bool ignoreEmpty) {
  return delimCountTokensImpl(delim, sp, ignoreEmpty);
}

size_t delimCountTokens(StringPiece delim, StringPiece sp, bool ignoreEmpty) {
  return delimCountTokensImpl(delim, sp, ignoreEmpty);
}

} // namespace detail

} // namespace folly

#ifdef FOLLY_DEFINED_DMGL
#undef FOLLY_DEFINED_DMGL
#undef DMGL_NO_OPTS
#undef DMGL_PARAMS
#undef DMGL_ANSI
#undef DMGL_JAVA
#undef DMGL_VERBOSE
#undef DMGL_TYPES
#undef DMGL_RET_POSTFIX
#endif
