add_lld_unittests(LLDCommonTests
  MemoryTest.cpp
)

target_link_libraries(LLDCommonTests
  PRIVATE
  lldCommon
)
