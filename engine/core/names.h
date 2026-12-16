// SPDX-License-Identifier: MIT OR Apache-2.0
#pragma once
#include "table.h"

namespace physika::core {
enum Flag : uint32_t { alive = 1, kinematic = 2, asleep = 4, certified = 8 };
enum class Link : uint32_t { fixed, point, hinge, slider, piston, generic, spring, motor, glue, pin };
enum class Event : uint32_t { fracture_break, impact, birth, death };
struct Name { const char *name; Type type; uint8_t lanes; const char *unit; };
inline constexpr Name standard[] = {
  {"id",Type::u64,1,""}, {"P",Type::f32,3,"m"}, {"v",Type::f32,3,"m/s"},
  {"orient",Type::f32,4,""}, {"w",Type::f32,3,"rad/s"}, {"turn",Type::f32,4,""},
  {"scale",Type::f32,3,""}, {"proto",Type::u32,1,""}, {"material",Type::u32,1,""},
  {"mass",Type::f32,1,"kg"}, {"pscale",Type::f32,1,"m"}, {"age",Type::f32,1,"s"},
  {"life",Type::f32,1,"s"}, {"flags",Type::u32,1,""}, {"rest",Type::f32,3,"m"},
  {"C",Type::f32,9,"1/s"}, {"F",Type::f32,9,""}, {"a",Type::u64,1,""},
  {"b",Type::u64,1,""}, {"type",Type::u32,1,""}, {"break_force",Type::f32,1,"N"},
  {"area",Type::f32,1,"m^2"}, {"broken",Type::i64,1,"tick"}, {"kind",Type::u32,1,""},
  {"tick",Type::i64,1,"tick"}, {"frac",Type::f32,1,""}, {"N",Type::f32,3,""},
  {"impulse",Type::f32,1,"N*s"}, {"site_first",Type::u32,1,""}, {"site_count",Type::u32,1,""},
  {"density",Type::f32,1,"1/m"}, {"rho",Type::f32,1,"kg/m^3"}, {"temperature",Type::f32,1,"K"},
  {"fuel",Type::f32,1,""}, {"flame",Type::f32,1,"1/s"}, {"vel",Type::f32,3,"m/s"},
  {"surface",Type::f32,1,"m"}, {"solid_frac",Type::f32,3,""}, {"solid_vel",Type::f32,3,"m/s"}
};
ColumnDecl column(std::string_view name, Role roles);
} // namespace physika::core
