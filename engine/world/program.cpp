// SPDX-License-Identifier: MIT OR Apache-2.0
#include "program.h"
#include "kernels/program_ops.h"
#include <algorithm>
#include <sstream>
#include <locale>
#include <cmath>
#include <cstring>
#include "force_program.cpp"

namespace physika::world {
namespace {
// Parse only a closed expression subset. No host source reaches a native
// compiler, include resolver or GPU driver. Scalar registers are splatted.
struct Compiler {
  const core::ForceProgram &source;
  std::map<std::string,uint32_t> bodies;
  Program result{};
  std::string_view text;
  size_t pos = 0;
  struct Value { uint32_t slot; bool scalar; };

  [[noreturn]] void fail(std::string message) const {
    throw core::Error("rigid.program", message + " at byte " + std::to_string(pos),
                      "Use pure float3 expressions with declared inputs and body IDs.", std::string(text));
  }
  void space() {
    while (pos < text.size() && std::string_view(" \t\n\r").find(text[pos]) != text.npos) ++pos;
  }
  bool take(char c) {
    space();
    if (pos == text.size() || text[pos] != c) return false;
    ++pos;
    return true;
  }
  void expect(char c) {
    if (!take(c)) fail(std::string("Expected ") + c);
  }
  std::string name() {
    space();
    auto first = pos;
    while (pos < text.size()) {
      char c = text[pos];
      if (!(c=='_' || (c>='a' && c<='z') || (c>='A' && c<='Z') ||
            (pos>first && c>='0' && c<='9'))) break;
      ++pos;
    }
    if (pos==first) fail("Expected identifier");
    return std::string(text.substr(first,pos-first));
  }
  Value emit(bool scalar, uint32_t op, uint32_t a=0, uint32_t b=0, uint32_t c=0) {
    auto index = uint32_t(result.code.size()/4);
    if (index >= FP_LIMIT) fail("Force program exceeds 64 instructions");
    result.code.insert(result.code.end(), {op,a,b,c});
    return {index,scalar};
  }
  Value literal(float x, float y, float z, bool scalar) {
    float values[]{x,y,z};
    uint32_t bits[3];
    std::memcpy(bits,values,sizeof(bits));
    return emit(scalar,FP_LITERAL,bits[0],bits[1],bits[2]);
  }
  uint32_t other() {
    expect('.');
    auto it = bodies.find(name());
    if (it==bodies.end()) fail("Undeclared body");
    return it->second;
  }
  Value atom(unsigned depth) {
    space();
    if (text.substr(pos,2)=="--") fail("Decrement is not allowed");
    if (take('-')) {
      auto v = expr(depth+1,3);
      return emit(v.scalar,FP_NEG,v.slot);
    }
    if (take('(')) {
      auto v = expr(depth+1);
      expect(')');
      return v;
    }
    if (pos < text.size() && (text[pos]=='.' || (text[pos]>='0' && text[pos]<='9'))) {
      std::istringstream stream{std::string(text.substr(pos))};
      stream.imbue(std::locale::classic());
      float x;
      if (!(stream >> x) || !std::isfinite(x)) fail("Invalid numeric constant");
      pos = stream.eof() ? text.size() : pos + size_t(stream.tellg());
      return literal(x,x,x,true);
    }
    auto id = name();
    if (id=="inputs") {
      expect('.');
      auto it = source.inputs.find(name());
      if (it==source.inputs.end()) fail("Undeclared input");
      auto &v = it->second;
      if (v.size()==1) return literal(v[0],v[0],v[0],true);
      if (v.size()!=3) fail("Expected scalar or vector input");
      return literal(v[0],v[1],v[2],false);
    }
    if (id=="p" || id=="bodies") {
      auto row = id=="p" ? UINT32_MAX : other();
      expect('.');
      auto key = name();
      if (key=="position") return emit(false,FP_POSITION,row);
      if (key=="velocity") return emit(false,FP_VELOCITY,row);
      if (key=="inverseMass") return emit(true,FP_INV_MASS,row);
      if (id=="p" && key=="time") return emit(true,FP_TIME);
      if (id=="p" && key=="dt") return emit(true,FP_DT);
      if (id=="p" && key=="id") {
        space();
        if (text.substr(pos,2)!="==") fail("Expected id comparison");
        pos += 2;
        if (name()!="bodies") fail("Compare id with a declared body");
        auto body = other();
        expect('.');
        if (name()!="id") fail("Expected body id");
        return emit(true,FP_SAME,body);
      }
      fail("Unknown body member");
    }
    expect('(');
    auto a = expr(depth+1);
    if (take(')')) {
      if (id=="float3") return {a.slot,false};
      if (id=="length") return emit(true,FP_LENGTH,a.slot);
      if (id=="normalize" && !a.scalar) return emit(false,FP_NORMALIZE,a.slot);
      if (id=="abs") return emit(a.scalar,FP_ABS,a.slot);
      if (id=="sqrt") return emit(a.scalar,FP_SQRT,a.slot);
      if (id=="sin") return emit(a.scalar,FP_SIN,a.slot);
      if (id=="cos") return emit(a.scalar,FP_COS,a.slot);
      fail("Unsupported unary function or type");
    }
    expect(',');
    auto b = expr(depth+1);
    if (id=="float3") {
      expect(',');
      auto c = expr(depth+1);
      expect(')');
      if (!a.scalar || !b.scalar || !c.scalar) fail("Expected scalar components");
      return emit(false,FP_VECTOR,a.slot,b.slot,c.slot);
    }
    expect(')');
    if (id=="dot" && !a.scalar && !b.scalar) return emit(true,FP_DOT,a.slot,b.slot);
    if (id=="cross" && !a.scalar && !b.scalar) return emit(false,FP_CROSS,a.slot,b.slot);
    if (id=="min" || id=="max") return emit(a.scalar && b.scalar,id=="min"?FP_MIN:FP_MAX,a.slot,b.slot);
    fail("Unsupported binary function or type");
  }
  Value expr(unsigned depth, int precedence=0) {
    if (depth>32) fail("Expression nesting exceeds 32");
    auto a = atom(depth);
    if (take('.')) {
      auto k = name();
      auto axis = std::string_view("xyz").find(k);
      if (a.scalar || k.size()!=1 || axis==text.npos) fail("Expected vector component");
      a = emit(true,FP_COMPONENT,a.slot,uint32_t(axis));
    }
    while (true) {
      space();
      if (pos==text.size()) return a;
      char c = text[pos];
      int level = c=='+' || c=='-' ? 1 : c=='*' || c=='/' ? 2 : 0;
      if (level<=precedence) break;
      if ((c=='+' || c=='-') && pos+1<text.size() && text[pos+1]==c)
        fail("Increment and decrement are not allowed");
      ++pos;
      auto b = expr(depth+1,level);
      auto op = c=='+' ? FP_ADD : c=='-' ? FP_SUB : c=='*' ? FP_MUL : FP_DIV;
      a = emit(a.scalar && b.scalar,op,a.slot,b.slot);
    }
    if (!precedence && take('?')) {
      if (!a.scalar) fail("Expected scalar condition");
      auto yes = expr(depth+1);
      expect(':');
      auto no = expr(depth+1);
      a = emit(yes.scalar && no.scalar,FP_SELECT,a.slot,yes.slot,no.slot);
    }
    return a;
  }
  uint32_t output(std::string_view source_text) {
    text = source_text;
    pos = 0;
    if (text.empty() || text.size()>4096) fail("Expected 1 to 4096 expression bytes");
    auto v = expr(0);
    space();
    if (pos!=text.size()) fail("Unexpected token");
    if (v.scalar) fail("Expected float3 result");
    return v.slot;
  }
};
}

Program compile(const core::ForceProgram &source, const std::function<uint32_t(core::Id)> &resolve) {
  Compiler c{source, {}, {}, {}};
  for (auto &[name,id] : source.bodies) c.bodies.emplace(name,resolve(id));
  auto &targets = c.result.targets;
  for (auto id : source.targets) targets.push_back(resolve(id));
  std::sort(targets.begin(),targets.end());
  if (targets.empty() || std::adjacent_find(targets.begin(),targets.end())!=targets.end())
    c.fail("Expected distinct target bodies");
  c.result.force = c.output(source.force);
  c.result.torque = c.output(source.torque);
  return std::move(c.result);
}

void evaluate(const Program &p, const float *state, size_t bodies, float time, float dt,
              size_t begin, size_t end, float *loads) {
  uint32_t params[]{uint32_t(end-begin),uint32_t(p.code.size()/4),0,0,p.force,p.torque};
  std::memcpy(params+2,&time,4);
  std::memcpy(params+3,&dt,4);
  GlobalParams_0 globals{{params,6},{const_cast<uint32_t *>(p.code.data()),p.code.size()},
                         {const_cast<uint32_t *>(p.targets.data()+begin),end-begin},
                         {const_cast<float *>(state),8*bodies},{loads,6*bodies}};
  ComputeVaryingInput range{};
  range.endGroupID = {uint32_t((end-begin+63)/64),1,1};
  force_program(&range,nullptr,&globals);
}
}
