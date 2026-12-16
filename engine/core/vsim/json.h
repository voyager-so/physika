// SPDX-License-Identifier: MIT OR Apache-2.0
#pragma once
#include "../vsim.h"
#include <charconv>
#include <cmath>
#include <cstring>
#include <limits>
#include <set>
#include <type_traits>
#include <unordered_set>
#include <yyjson.h>
namespace physika::core::vsim {
using std::string;
using std::string_view;
using std::to_string;

inline void check(bool ok, string_view what) {
  if (!ok)
    throw Error("vsim.invalid", "Invalid or missing " + string(what),
                "Regenerate the scene or take.", string(what));
}

// Borrowed, strictly typed read view. No implicit narrowing or missing/null
// conflation.
struct Value {
  yyjson_val *p;
  bool null() const { return yyjson_is_null(p); }
  bool has(const char *key) const { return yyjson_obj_get(p, key); }
  Value operator[](const char *key) const {
    auto v = yyjson_obj_get(p, key);
    check(v, key);
    return {v};
  }
  string str() const {
    check(yyjson_is_str(p), "string");
    return yyjson_get_str(p);
  }
  uint64_t number(uint64_t max = UINT64_MAX) const {
    check(yyjson_is_uint(p) && yyjson_get_uint(p) <= max, "unsigned integer");
    return yyjson_get_uint(p);
  }
  uint32_t count() const { return uint32_t(number(UINT32_MAX)); }
  int64_t tick() const { return int64_t(number(INT64_MAX)); }
  int32_t coord() const {
    check(yyjson_is_sint(p) ? yyjson_get_sint(p) >= INT32_MIN
                            : number(INT32_MAX) <= INT32_MAX,
          "coordinate");
    return int32_t(yyjson_get_sint(p));
  }
  double real() const {
    check(yyjson_is_num(p) && std::isfinite(yyjson_get_num(p)), "number");
    return yyjson_get_num(p);
  }
  float scalar() const {
    auto d = real();
    check(std::abs(d) <= std::numeric_limits<float>::max(), "float");
    return float(d);
  }
  size_t size() const {
    check(yyjson_is_obj(p) || yyjson_is_arr(p), "object or array");
    return yyjson_get_len(p);
  }
  template <class F> void each(F f) const {
    check(yyjson_is_arr(p), "array");
    size_t i, n;
    yyjson_val *v;
    yyjson_arr_foreach(p, i, n, v) f(Value{v});
  }
  template <class F> void items(F f) const {
    check(yyjson_is_obj(p), "object");
    size_t i, n;
    yyjson_val *k, *v;
    yyjson_obj_foreach(p, i, n, k, v) f(yyjson_get_str(k), Value{v});
  }
  template <class A> A vec() const {
    A a{};
    check(size() == a.size(), "vector length");
    size_t i = 0;
    each([&](Value v) {
      using T = typename A::value_type;
      if constexpr (std::is_same_v<T, float>)
        a[i++] = v.scalar();
      else if constexpr (std::is_same_v<T, double>)
        a[i++] = v.real();
      else
        a[i++] = v.coord();
    });
    return a;
  }
  void validate(int depth = 0) const {
    check(depth <= 64, "JSON nesting");
    if (yyjson_is_obj(p)) {
      // Most objects are small fixed-width rows. Avoid a heap allocation
      // per member while still bounding the work for large dictionaries.
      std::array<string_view, 8> small;
      std::unordered_set<string_view> keys;
      size_t i, n;
      yyjson_val *k, *v;
      yyjson_obj_foreach(p, i, n, k, v) {
        Value{k}.validate(depth + 1);
        string_view key(yyjson_get_str(k), yyjson_get_len(k));
        if (n <= small.size()) {
          for (size_t j = 0; j < i; j++)
            check(small[j] != key, "duplicate key");
          small[i] = key;
        } else
          check(keys.insert(key).second, "duplicate key");
        Value{v}.validate(depth + 1);
      }
    } else if (yyjson_is_arr(p))
      each([&](Value v) { v.validate(depth + 1); });
    else if (yyjson_is_str(p))
      check(!std::memchr(yyjson_get_str(p), 0, yyjson_get_len(p)),
            "NUL in JSON string");
  }
};

struct Json {
  std::unique_ptr<yyjson_doc, decltype(&yyjson_doc_free)> doc;
  explicit Json(string_view s)
      : doc(yyjson_read(s.data(), s.size(), 0), yyjson_doc_free) {
    check(bool(doc), "UTF-8 JSON");
    root().validate();
  }
  Value root() const { return {yyjson_doc_get_root(doc.get())}; }
};

using Node = yyjson_mut_val *;
struct Output {
  std::unique_ptr<yyjson_mut_doc, decltype(&yyjson_mut_doc_free)> owner{
      yyjson_mut_doc_new(nullptr), yyjson_mut_doc_free};
  yyjson_mut_doc *d = owner.get();
  Output() {
    if (!d)
      throw std::bad_alloc();
  }
  Node obj() { return alloc(yyjson_mut_obj(d)); }
  Node arr() { return alloc(yyjson_mut_arr(d)); }
  Node alloc(Node n) {
    if (!n)
      throw std::bad_alloc();
    return n;
  }
  Node val(Node n) { return alloc(n); }
  Node val(Value v) { return alloc(yyjson_val_mut_copy(d, v.p)); }
  Node val(const string &s) {
    check(s.find('\0') == string::npos, "NUL in string");
    return alloc(yyjson_mut_strncpy(d, s.data(), s.size()));
  }
  Node val(const char *s) { return val(string(s)); }
  template <class T> Node val(T x) {
    if constexpr (std::is_same_v<T, bool>)
      return alloc(yyjson_mut_bool(d, x));
    else if constexpr (std::is_floating_point_v<T>) {
      check(std::isfinite(x), "finite number");
      return alloc(yyjson_mut_real(d, x));
    } else if constexpr (std::is_signed_v<T>)
      return alloc(yyjson_mut_sint(d, x));
    else
      return alloc(yyjson_mut_uint(d, x));
  }
  Node nil() { return alloc(yyjson_mut_null(d)); }
  template <class T> Node put(Node o, const string &key, const T &x) {
    Node v = val(x);
    check(yyjson_mut_obj_add(o, val(key), v), "JSON member");
    return v;
  }
  template <class T> void append(Node a, const T &x) {
    check(yyjson_mut_arr_append(a, val(x)), "JSON element");
  }
  string dump(Node n) {
    yyjson_mut_doc_set_root(d, n);
    size_t len = 0;
    std::unique_ptr<char, decltype(&free)> s(yyjson_mut_write(d, 0, &len),
                                             free);
    check(bool(s), "UTF-8 output");
    return {s.get(), len};
  }
};
} // namespace physika::core::vsim
