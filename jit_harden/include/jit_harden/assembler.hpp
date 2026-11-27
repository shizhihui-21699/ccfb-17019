#pragma once
//
// assembler.hpp — 与体系结构无关的发射层基础设施
//
//   CodeBuffer  : 累积机器码字节，记录重定位项
//   Label       : 前向/后向引用都支持的符号
//   Relocation  : 标签绑定后回填指令字段
//
// 随机填充（nop sled）依赖 Label 重定位：插桩可以在任何未绑定的
// 标签之前任意插入字节，绑定时按当前实际偏移回填，保证控制流不被破坏。
//
#include <cstdint>
#include <cstring>
#include <cassert>
#include <vector>
#include <string>

namespace jit_harden {
class CodeBuffer {
public:
    std::vector<uint8_t> code;

    void emit8(uint8_t v) { code.push_back(v); }
    void emit32(uint32_t v) {
        for (int i = 0; i < 4; ++i) code.push_back(static_cast<uint8_t>(v >> (8 * i)));
    }
    void emit64(uint64_t v) {
        for (int i = 0; i < 8; ++i)
            code.push_back(static_cast<uint8_t>(v >> (8 * i)));
    }

    size_t size() const { return code.size(); }
    uint8_t* at(size_t off) { return code.data() + off; }
    const uint8_t* at(size_t off) const { return code.data() + off; }

    void patch32(size_t off, uint32_t v) {
        std::memcpy(code.data() + off, &v, sizeof(v));
    }
    void patch64(size_t off, uint64_t v) {
        std::memcpy(code.data() + off, &v, sizeof(v));
    }
};

// 重定位：记录“某条指令在 off 处引用了 label”。
// bind() 时由体系结构相关的 fixup() 完成字段回填。
struct Relocation {
    size_t   instrOff;   // 待回填指令的起始偏移
    uint32_t labelId;
    int      kind;       // 体系结构相关的重定位类型
};

class AssemblerBase {
public:
    CodeBuffer              buf;
    std::vector<Relocation> relocs;
    // labelId -> 绑定偏移；未绑定用 INVALID 表示
    std::vector<size_t>     labelPos;
    uint32_t                nextLabelId = 0;

    static constexpr size_t INVALID = static_cast<size_t>(-1);

    uint32_t newLabel() {
        uint32_t id = nextLabelId++;
        labelPos.push_back(INVALID);
        return id;
    }

    // 当前偏移处绑定标签。nop 填充只会插在“未绑定标签之前”，
    // 因此绑定后所有引用都能拿到最终偏移。
    void bind(uint32_t labelId) {
        assert(labelPos[labelId] == INVALID);
        labelPos[labelId] = buf.size();
    }

    void recordReloc(uint32_t labelId, int kind) {
        relocs.push_back(Relocation{buf.size(), labelId, kind});
    }

    // 由各平台子类实现：按 kind 回填 instrOff 处引用 targetOff 的指令。
    virtual void fixup(int kind, size_t instrOff, size_t targetOff) = 0;

    // 所有标签绑定后调用，解析全部重定位。
    void resolveAll() {
        for (const auto& r : relocs) {
            assert(labelPos[r.labelId] != INVALID);
            fixup(r.kind, r.instrOff, labelPos[r.labelId]);
        }
        relocs.clear();
    }

    size_t size() const { return buf.size(); }
};

}  // namespace jit_harden
