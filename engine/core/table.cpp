// SPDX-License-Identifier: MIT OR Apache-2.0
#include "intent.h"
#include <cstring>
#include <new>
#include <set>

namespace physika::core {
ColumnDecl column(std::string_view name, Role roles) {
  for (auto &s : standard)
    if (name == s.name) return {s.name, s.type, s.lanes, roles, s.unit};
  throw Error("core.column", "Unknown standard column", "Use a name from names.h", std::string(name));
}

size_t ColumnDecl::stride() const {
  if (type < Type::u8 || type > Type::f32 || roles > BOTH ||
      !lanes || (lanes > 4 && !(type == Type::f32 && lanes == 9)))
    throw Error("core.schema", "Invalid column type, lanes or roles", "Check the schema", name);
  return lanes * (type == Type::u8 ? 1 : type == Type::i64 || type == Type::u64 ? 8 : 4);
}

void AlignedFree::operator()(std::byte *p) const noexcept {
  ::operator delete(p, std::align_val_t(64));
}

Table::Table(TableDecl schema) : schema_(std::move(schema)), storage_(schema_.columns.size()) {
  std::set<std::string_view> names;
  for (auto &d : schema_.columns) {
    d.stride();
    if (d.name.empty() || !names.insert(d.name).second)
      throw Error("core.schema", "Empty or duplicate column", "Give each column a unique name", d.name);
  }
  auto n = capacity();
  schema_.capacity = 0;
  reserve(n);
}

void Table::reserve(uint32_t n) {
  if (n <= capacity()) return;
  decltype(storage_) buffers(storage_.size());
  for (size_t i = 0; i < buffers.size(); ++i) {
    size_t stride = schema_.columns[i].stride();
    if (n > SIZE_MAX / stride)
      throw Error("core.capacity", "Column too large", "Reduce row count", schema_.name);
    buffers[i].reset(static_cast<std::byte *>(::operator new(n * stride, std::align_val_t(64))));
    if (count_) std::memcpy(buffers[i].get(), data(i), count_ * stride);
  }
  storage_.swap(buffers);
  schema_.capacity = n;
}

void Table::resize(uint32_t n) {
  if (n > capacity())
    throw Error("core.capacity", "Row count exceeds capacity", "Reserve more rows", schema_.name);
  count_ = n;
}

size_t Table::index(std::string_view name) const {
  for (size_t i = 0; i < storage_.size(); ++i)
    if (schema_.columns[i].name == name) return i;
  throw Error("core.column", "Missing column", "Check the table schema", std::string(name), schema_.name);
}

void Table::mismatch(std::string_view name) const {
  throw Error("core.type", "Column type or lanes mismatch", "Check the table schema",
              std::string(name), schema_.name);
}
} // namespace physika::core
