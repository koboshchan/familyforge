file(READ "${STAGE1_METAL}" STAGE1_SRC)
file(READ "${STAGE2_METAL}" STAGE2_SRC)

set(HEADER_TEXT "// Auto-generated from relax_metal_stage1.metal and relax_metal_stage2.metal\n#pragma once\n\nnamespace ff::detail {\n\ninline constexpr const char* kMetalStage1ShaderSource = R\"FF_METAL_S1(\n${STAGE1_SRC}\n)FF_METAL_S1\";\n\ninline constexpr const char* kMetalStage2ShaderSource = R\"FF_METAL_S2(\n${STAGE2_SRC}\n)FF_METAL_S2\";\n\n}  // namespace ff::detail\n")
file(WRITE "${OUT_HEADER}" "${HEADER_TEXT}")
