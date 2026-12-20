// SPDX-License-Identifier: MIT OR Apache-2.0
#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace physika::core {
enum class Type : uint32_t { u8 = 1, u32, i32, i64, u64, f32 };
enum Role : uint8_t { SCRATCH = 0, PUBLISHED = 1, STATE = 2, BOTH = 3 };
struct ColumnDecl {
  std::string name;
  Type type;
  uint8_t lanes = 1, roles = SCRATCH;
  std::string unit;
  size_t stride() const; // validates type, lanes and roles
};
struct TableDecl {
  std::string name;
  std::vector<ColumnDecl> columns;
  uint32_t capacity = 0;
};
struct AlignedFree {
  void operator()(std::byte *) const noexcept;
};

// One generation. Resolve names once, outside row loops. Pointers survive resize,
// but reserve, destruction and recycling the generation invalidate views.
class Table {
 public:
  explicit Table(TableDecl);
  const TableDecl &schema() const noexcept { return schema_; }
  uint32_t count() const noexcept { return count_; }
  uint32_t capacity() const noexcept { return schema_.capacity; }
  void reserve(uint32_t);
  void resize(uint32_t); // no allocation, refuses above capacity
  bool has(std::string_view name) const {
    return std::any_of(schema_.columns.begin(),schema_.columns.end(),
                       [&](auto &c){ return c.name == name; });
  }
  size_t index(std::string_view) const;
  const void *data(size_t i) const { return storage_.at(i).get(); }
  void *data(size_t i) { return storage_.at(i).get(); }

  // Packed scalar array, component j of row i at i*lanes+j.
  template<class T> const T *get(std::string_view name, uint8_t lanes = 1) const {
    auto i = index(name);
    const auto &d = schema_.columns.at(i);
    if (d.type != type_of<T>() || d.lanes != lanes) mismatch(name);
    return static_cast<const T *>(data(i));
  }
  template<class T> T *get(std::string_view name, uint8_t lanes = 1) {
    return const_cast<T *>(static_cast<const Table &>(*this).get<T>(name, lanes));
  }
 private:
  template<class T> static constexpr Type type_of() = delete;
  [[noreturn]] void mismatch(std::string_view) const;
  TableDecl schema_;
  uint32_t count_ = 0;
  std::vector<std::unique_ptr<std::byte, AlignedFree>> storage_;
};
template<> constexpr Type Table::type_of<uint8_t>() { return Type::u8; }
template<> constexpr Type Table::type_of<uint32_t>() { return Type::u32; }
template<> constexpr Type Table::type_of<int32_t>() { return Type::i32; }
template<> constexpr Type Table::type_of<int64_t>() { return Type::i64; }
template<> constexpr Type Table::type_of<uint64_t>() { return Type::u64; }
template<> constexpr Type Table::type_of<float>() { return Type::f32; }
using Tables = std::map<std::string, Table, std::less<>>;
} // namespace physika::core
