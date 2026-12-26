//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "clang/CIR/IR/DataLayoutSpec.h"
#include "clang/CIR/IR/Hooks.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/ADT/StringSwitch.h"
#include "llvm/IR/DataLayout.h"
#include "llvm/Support/InterleavedRange.h"

using namespace cir;

static constexpr StringLiteral ptrKey = "!cir.ptr<!cir.void>";
static constexpr StringLiteral bitIntKey = "!cir.int<u, 1, bitint>";
static constexpr StringLiteral vectorKey = "!cir.vector<1 x !cir.int<u, 8>>";
static constexpr StringLiteral vtableKey = "!cir.vtable_entry";
static constexpr StringLiteral endiannessKey = "\"dlti.endianness\"";

//===----------------------------------------------------------------------===//
// Text
//===----------------------------------------------------------------------===//

// The length of the text before the first `c` that is not in a string or in
// brackets.
static size_t findTopLevel(StringRef text, char c) {
  int depth = 0;
  for (size_t i = 0; i < text.size(); ++i) {
    if (depth == 0 && text[i] == c)
      return i;
    if (text.substr(i).starts_with("->"))
      ++i;
    else if (StringRef("<([{").contains(text[i]))
      ++depth;
    else if (StringRef(">)]}").contains(text[i]))
      --depth;
    else if (text[i] == '"')
      while (++i < text.size() && text[i] != '"')
        i += text[i] == '\\';
  }
  return text.size();
}

// Splits off and returns the text before a top-level `c`.
static StringRef takeUntil(StringRef &text, char c) {
  size_t n = findTopLevel(text, c);
  StringRef head = text.take_front(n).trim();
  text = text.drop_front(std::min(n + 1, text.size()));
  return head;
}

// Appends `text` with one space for each run of spaces, after each comma, and
// on each side of a top-level colon.
static void appendNormalized(std::string &out, StringRef text) {
  size_t colon = findTopLevel(text, ':');
  auto addSpace = [&] {
    if (!out.empty() && out.back() != ' ')
      out += ' ';
  };
  for (size_t i = 0; i < text.size(); ++i) {
    if (text[i] == '"') {
      size_t start = i;
      while (++i < text.size() && text[i] != '"')
        i += text[i] == '\\';
      out += text.slice(start, i + 1);
    } else if (llvm::isSpace(text[i])) {
      addSpace();
    } else if (i == colon) {
      addSpace();
      out += ": ";
    } else {
      out += text[i];
      if (text[i] == ',')
        out += ' ';
    }
  }
}

// Calls `fn(key, value)` for each entry, until it returns false.
static bool forEachEntry(StringRef body,
                         function_ref<bool(StringRef, StringRef)> fn) {
  body = body.trim();
  for (bool more = !body.empty(); more;) {
    more = findTopLevel(body, ',') != body.size();
    StringRef value = takeUntil(body, ',');
    char separator = '=';
    if (value.consume_front("#dlti.dl_entry<") && value.consume_back(">"))
      separator = ',';
    StringRef key = takeUntil(value, separator);
    if (!fn(key, value.trim()))
      return false;
  }
  return true;
}

// The integer after `name = ` in `#cir.x_spec<name = 1, other = 2>`.
static std::optional<uint64_t> getParam(StringRef value, StringRef name) {
  StringRef params = value.drop_front(value.find('<') + 1).drop_back();
  std::optional<uint64_t> result;
  forEachEntry(params, [&](StringRef key, StringRef text) {
    uint64_t n;
    if (key == name && !text.getAsInteger(10, n))
      result = n;
    return !result;
  });
  return result;
}

// The numbers of `dense<[v0, v1]> : vector<Nxi64>`, or of
// `dense<v> : vector<Nxi64>`, which stands for N equal numbers.
static SmallVector<StringRef, 4> getDense(StringRef value) {
  auto [numbers, type] = value.split('>');
  numbers.consume_front("dense<");
  SmallVector<StringRef, 4> parts;
  numbers.trim("[]").split(parts, ',');
  for (StringRef &part : parts)
    part = part.trim();
  unsigned count = 0;
  type = type.drop_front(type.find('<') + 1);
  if (parts.size() == 1 && !type.consumeInteger(10, count))
    parts.resize(count, parts[0]);
  return parts;
}

// Whether `value` is `dense<N> : vector<COUNTxi64>` or lists COUNT numbers.
static bool isDense(StringRef value, ArrayRef<unsigned> counts) {
  auto [numbers, type] = value.split(" : ");
  if (!numbers.consume_front("dense<") || !numbers.consume_back(">") ||
      !type.consume_front("vector<") || !type.consume_back("xi64>"))
    return false;
  SmallVector<StringRef, 4> parts = getDense(value);
  unsigned count, n;
  return !type.getAsInteger(10, count) && llvm::is_contained(counts, count) &&
         parts.size() == count &&
         numbers.starts_with("[") == numbers.ends_with("]") &&
         llvm::none_of(
             parts, [&](StringRef part) { return part.getAsInteger(10, n); });
}

// The width of the key `iN`, or 0 for another key.
static unsigned getIntegerKeyWidth(StringRef key) {
  unsigned width;
  return key.consume_front("i") && !key.getAsInteger(10, width) ? width : 0;
}

//===----------------------------------------------------------------------===//
// DataLayoutSpecAttr
//===----------------------------------------------------------------------===//

const NodeInfo DataLayoutSpecAttr::info = {"dl_spec", ~0u,     0,      nullptr,
                                           nullptr,   nullptr, nullptr};

DataLayoutSpecAttr
DataLayoutSpecAttr::getChecked(function_ref<InFlightDiagnostic()> emitError,
                               Context *ctx, StringRef body) {
  std::string text;
  StringSet<> keys;
  if (!forEachEntry(body, [&](StringRef key, StringRef value) {
        if (key == "\"\"") {
          emitError() << "empty string as DLTI key is not allowed";
          return false;
        }
        if (!text.empty())
          text += ", ";
        size_t start = text.size();
        appendNormalized(text, key);
        if (!keys.insert(StringRef(text).drop_front(start)).second) {
          emitError() << "repeated DLTI key: "
                      << StringRef(text).drop_front(start);
          return false;
        }
        text += " = ";
        appendNormalized(text, value);
        return true;
      }))
    return {};
  return getUniqued(ctx, StringRef(text));
}

DataLayoutSpecAttr DataLayoutSpecAttr::get(Context *ctx, StringRef body) {
  return getChecked(detail::getDefaultDiagnosticEmitFn(ctx), ctx, body);
}

StringRef DataLayoutSpecAttr::lookup(StringRef key) const {
  StringRef result;
  forEachEntry(getValue(), [&](StringRef k, StringRef value) {
    if (k == key)
      result = value;
    return result.empty();
  });
  return result;
}

LogicalResult
DataLayoutSpecAttr::verify(function_ref<InFlightDiagnostic()> emitError) const {
  struct Rule {
    StringLiteral prefix, key, spec, what;
  };
  static constexpr Rule rules[] = {
      {"!cir.ptr<", ptrKey, "#cir.ptr_spec", ""},
      {"!cir.int<", bitIntKey, "#cir.bitint_spec", "_BitInt"},
      {"!cir.vector<", vectorKey, "#cir.vector_spec", "vector"},
      {vtableKey, vtableKey, "#cir.vtable_kind", ""},
  };
  if (!forEachEntry(getValue(), [&](StringRef key, StringRef value) {
        const Rule *rule = llvm::find_if(
            rules, [&](const Rule &r) { return key.starts_with(r.prefix); });
        if (rule == std::end(rules)) {
          if (!key.starts_with("!cir."))
            return true;
          emitError() << "unexpected data layout entry for '" << key << "'";
          return false;
        }
        if (!rule->what.empty() && key != rule->key) {
          emitError() << "expected " << rule->what
                      << " data layout entry to be keyed on '" << rule->key
                      << "', got '" << key << "'";
          return false;
        }
        if (value.take_until([](char c) { return c == '<'; }) != rule->spec) {
          emitError() << "expected layout attribute for '" << key
                      << "' to be a " << rule->spec << " attribute";
          return false;
        }
        if (rule->prefix != "!cir.ptr<" || key == ptrKey)
          return true;
        if (key.starts_with("!cir.ptr<!cir.void,"))
          emitError()
              << "!cir.ptr data layout entries are currently limited to "
                 "the default address space";
        else
          emitError() << "expected !cir.ptr data layout entry for '" << key
                      << "' to use !cir.void as pointee";
        return false;
      }))
    return failure();
  return success(forEachEntry(getValue(), [&](StringRef key, StringRef value) {
    if (key == endiannessKey && value != "\"little\"" && value != "\"big\"") {
      emitError() << "'dlti.endianness' data layout entry is expected to be "
                     "either 'big' or 'little'";
      return false;
    }
    if (key.starts_with("\"dlti.") &&
        !llvm::is_contained(
            {"endianness", "default_memory_space", "alloca_memory_space",
             "program_memory_space", "global_memory_space", "stack_alignment",
             "function_pointer_alignment", "legal_int_widths", "mangling_mode"},
            key.drop_front(6).drop_back())) {
      emitError() << "unknown data layout entry name: "
                  << key.drop_front().drop_back();
      return false;
    }
    return true;
  }));
}

bool DataLayoutSpecAttr::isCompatibleWith(DataLayoutSpecAttr outer) const {
  return forEachEntry(getValue(), [&](StringRef key, StringRef value) {
    StringRef old = outer.lookup(key);
    if (old.empty() || old == value)
      return true;
    if (key == bitIntKey || key == vectorKey)
      return getParam(old, "max_align") == getParam(value, "max_align");
    if (key != ptrKey)
      return !key.starts_with('"') && key != vtableKey;
    // A nested layout may lower the alignment of pointers.
    uint64_t oldABI = getParam(old, "abi").value_or(0);
    uint64_t newABI = getParam(value, "abi").value_or(0);
    return getParam(old, "size") == getParam(value, "size") &&
           oldABI >= newABI && (newABI == 0 || oldABI % newABI == 0);
  });
}

using EmitErrorAt =
    function_ref<InFlightDiagnostic(const char *, const Twine &)>;

// Checks the parameters of the value of an entry.
static LogicalResult checkSpecParams(StringRef value, EmitErrorAt error) {
  static constexpr StringLiteral ptrParams[] = {"size", "abi", "preferred",
                                                "index"};
  static constexpr StringLiteral alignParams[] = {"max_align"};
  StringRef spec = value.take_until([](char c) { return c == '<'; });
  bool isPtr = spec == "#cir.ptr_spec", isVTable = spec == "#cir.vtable_kind";
  if (!isPtr && !isVTable && spec != "#cir.bitint_spec" &&
      spec != "#cir.vector_spec")
    return success();
  if (spec.size() == value.size())
    return error(spec.end(), "expected '<'");
  StringRef params = value.drop_front(spec.size() + 1).drop_back().ltrim();
  if (isVTable) {
    if (llvm::is_contained({"standard", "relative"}, params.rtrim()))
      return success();
    return error(params.data(),
                 "expected one of [standard, relative] for layout of the C++ "
                 "vtables, got: ")
           << params;
  }

  ArrayRef<StringLiteral> names = isPtr ? ArrayRef(ptrParams) : alignParams;
  std::array<std::optional<uint32_t>, 4> values;
  auto parseParam = [&](StringRef key, StringRef text) -> LogicalResult {
    size_t i = llvm::find(names, key) - names.begin();
    if (i == names.size() || values[i])
      return error(text.data(), "duplicate or unknown struct parameter name: ")
             << key;
    if (text.getAsInteger(10, values[i].emplace()))
      return error(text.data(), "expected integer value");
    return success();
  };
  if (!forEachEntry(params, [&](StringRef key, StringRef text) {
        return succeeded(parseParam(key, text));
      }))
    return failure();
  for (auto [i, name] : llvm::enumerate(names))
    if (!values[i] && name != "index")
      return error(params.end(), "struct is missing required parameter: ")
             << name;
  if (!isPtr) {
    if (*values[0] < 8 || !llvm::isPowerOf2_32(*values[0]))
      return error(spec.end(),
                   "max_align must be a power of two of at least 8");
    return success();
  }
  for (auto [i, name] : llvm::enumerate(names))
    if (values[i].value_or(0) % 8)
      return error(spec.end(), name + " entry must be divisible by 8");
  if (*values[1] > *values[2])
    return error(spec.end(), "preferred alignment is expected to be at least "
                             "as large as ABI alignment");
  return success();
}

// Whether `key` is a string or the full spelling of a type. Aliases are not
// resolved here.
static bool isKey(StringRef key) {
  if (key.starts_with('"') || key == "index" || key.starts_with("vector<"))
    return true;
  if (key.consume_front("!"))
    return key.contains('.');
  return (key.consume_front("i") || key.consume_front("f")) && !key.empty() &&
         llvm::all_of(key, llvm::isDigit);
}

static LogicalResult checkEntry(StringRef key, StringRef value,
                                EmitErrorAt error) {
  if (!isKey(key))
    return error(key.data(), "expected attribute value");
  if (value.empty()) {
    bool hasEqual =
        StringRef(key.end(), value.data() - key.end()).contains('=');
    return error(value.data(),
                 hasEqual ? "expected attribute value" : "expected '='");
  }
  // A value has neither, unless a comma is missing or repeated.
  for (char c : {'=', ','})
    if (size_t n = findTopLevel(value, c); n != value.size())
      return error(value.data() + n, "expected '>'");
  bool isPtr = key.starts_with("!llvm.ptr");
  if (isPtr || key == "!llvm.struct<()>" || key.starts_with('i') ||
      key.starts_with('f')) {
    std::string text;
    appendNormalized(text, value);
    if (key != "index" &&
        !(isPtr ? isDense(text, {3, 4}) : isDense(text, {1, 2})))
      return error(value.data(), "expected a dense vector of i64");
    if (SmallVector<StringRef, 4> parts = getDense(text); key != "index") {
      uint64_t abi, preferred;
      parts[isPtr].getAsInteger(10, abi);
      parts[isPtr ? 2 : parts.size() - 1].getAsInteger(10, preferred);
      if (!abi && key != "!llvm.struct<()>")
        return error(value.data(), "expected a nonzero alignment");
      if (abi > preferred)
        return error(value.data(), "preferred alignment is expected to be at "
                                   "least as large as ABI alignment");
    }
  }
  return checkSpecParams(value, error);
}

//===----------------------------------------------------------------------===//
// Hooks
//===----------------------------------------------------------------------===//

bool cir::isDLTIAttribute(Attribute attr) {
  return llvm::isa<DataLayoutSpecAttr>(attr);
}

void cir::printDLTIAttribute(Attribute attr, AsmPrinter &printer) {
  printer << "#dlti.dl_spec<" << llvm::cast<DataLayoutSpecAttr>(attr).getValue()
          << ">";
}

Attribute cir::parseDLTIAttribute(AsmParser &parser, StringRef mnemonic,
                                  SMLoc loc) {
  if (mnemonic != DataLayoutSpecAttr::info.mnemonic) {
    parser.emitError(loc) << "unknown attribute `" << mnemonic
                          << "` in dialect `dlti`";
    return {};
  }
  StringRef body;
  if (failed(parser.parseBalancedBody(body)))
    return {};
  auto error = [&](const char *pos, const Twine &message) {
    return parser.emitError(SMLoc::getFromPointer(pos), message);
  };
  if (!forEachEntry(body, [&](StringRef key, StringRef value) {
        return succeeded(checkEntry(key, value, error));
      }))
    return {};
  return DataLayoutSpecAttr::getChecked([&] { return parser.emitError(loc); },
                                        parser.getContext(), body);
}

//===----------------------------------------------------------------------===//
// Conversions
//===----------------------------------------------------------------------===//

DataLayoutSpecAttr cir::getDataLayoutSpec(Context *ctx,
                                          const llvm::DataLayout &dl,
                                          const TargetLayout &target) {
  std::string text;
  llvm::raw_string_ostream os(text);
  llvm::ListSeparator comma;
  auto bits = [](llvm::Align align) { return align.value() * 8; };
  auto addDense = [&](const Twine &key, ArrayRef<uint64_t> values) {
    os << comma << key << " = dense<";
    if (llvm::all_equal(values))
      os << values[0];
    else
      os << '[' << llvm::interleaved(values) << ']';
    os << "> : vector<" << values.size() << "xi64>";
  };

  for (const llvm::DataLayout::PrimitiveSpec &spec : dl.getIntegerSpecs())
    addDense("i" + Twine(spec.BitWidth),
             {bits(spec.ABIAlign), bits(spec.PrefAlign)});
  for (const llvm::DataLayout::PrimitiveSpec &spec : dl.getFloatSpecs())
    if (llvm::is_contained({16u, 32u, 64u, 80u, 128u}, spec.BitWidth))
      addDense("f" + Twine(spec.BitWidth),
               {bits(spec.ABIAlign), bits(spec.PrefAlign)});
  for (const llvm::DataLayout::PointerSpec &spec : dl.getPointerSpecs())
    addDense(spec.AddrSpace
                 ? "!llvm.ptr<" + std::to_string(spec.AddrSpace) + ">"
                 : std::string("!llvm.ptr"),
             {spec.BitWidth, bits(spec.ABIAlign), bits(spec.PrefAlign),
              spec.IndexBitWidth});
  // The key of all structs.
  addDense("!llvm.struct<()>", {bits(dl.getAggregateABIAlignment()),
                                bits(dl.getAggregatePrefAlignment())});

  os << comma << endiannessKey << " = \""
     << (dl.isLittleEndian() ? "little" : "big") << '"';
  // DataLayout::getManglingMode would need LLVMCore.
  StringRef mangling;
  for (StringRef spec : llvm::split(dl.getStringRepresentation(), '-'))
    if (spec.consume_front("m:"))
      mangling = spec;
  if (!mangling.empty())
    os << comma << "\"dlti.mangling_mode\" = \"" << mangling << '"';
  auto addAddrSpace = [&](StringRef name, unsigned addrSpace) {
    if (addrSpace)
      os << comma << "\"dlti." << name << "_memory_space\" = " << addrSpace
         << " : ui64";
  };
  addAddrSpace("program", dl.getProgramAddressSpace());
  addAddrSpace("global", dl.getDefaultGlobalsAddressSpace());
  addAddrSpace("alloca", dl.getAllocaAddrSpace());
  if (llvm::MaybeAlign align = dl.getStackAlignment())
    os << comma << "\"dlti.stack_alignment\" = " << bits(*align) << " : i64";
  if (llvm::MaybeAlign align = dl.getFunctionPtrAlign())
    os << comma
       << "\"dlti.function_pointer_alignment\" = "
          "#dlti.function_pointer_alignment<"
       << bits(*align) << ", function_dependent = "
       << (dl.getFunctionPtrAlignType() ==
                   llvm::DataLayout::FunctionPtrAlignType::
                       MultipleOfFunctionAlign
               ? "true"
               : "false")
       << '>';
  if (ArrayRef<unsigned> widths = dl.getLegalIntWidths(); !widths.empty())
    os << comma
       << "\"dlti.legal_int_widths\" = array<i32: " << llvm::interleaved(widths)
       << '>';

  os << comma << ptrKey << " = #cir.ptr_spec<size = " << target.pointerSize
     << ", abi = " << target.pointerABIAlign
     << ", preferred = " << target.pointerPreferredAlign
     << ", index = " << target.pointerIndexSize << '>';
  os << comma << bitIntKey
     << " = #cir.bitint_spec<max_align = " << target.bitIntMaxAlign << '>';
  if (target.vectorMaxAlign)
    os << comma << vectorKey
       << " = #cir.vector_spec<max_align = " << target.vectorMaxAlign << '>';
  if (target.relativeVTables)
    os << comma << vtableKey << " = #cir.vtable_kind<relative>";
  return DataLayoutSpecAttr::get(ctx, text);
}

static TargetLayout parseTargetLayout(DataLayoutSpecAttr spec) {
  TargetLayout layout;
  forEachEntry(spec.getValue(), [&](StringRef key, StringRef value) {
    auto addrSpace = [&] {
      unsigned n = 0;
      value.consumeInteger(10, n);
      return n;
    };
    if (key == endiannessKey) {
      layout.bigEndian = value == "\"big\"";
    } else if (key == "\"dlti.alloca_memory_space\"") {
      layout.allocaAddrSpace = addrSpace();
    } else if (key == "\"dlti.global_memory_space\"") {
      layout.globalsAddrSpace = addrSpace();
    } else if (key == "\"dlti.program_memory_space\"") {
      layout.programAddrSpace = addrSpace();
    } else if (key == ptrKey) {
      layout.pointerSize = getParam(value, "size").value_or(layout.pointerSize);
      layout.pointerABIAlign =
          getParam(value, "abi").value_or(layout.pointerABIAlign);
      layout.pointerPreferredAlign =
          getParam(value, "preferred").value_or(layout.pointerPreferredAlign);
      layout.pointerIndexSize =
          getParam(value, "index").value_or(layout.pointerSize);
    } else if (key == bitIntKey) {
      layout.bitIntMaxAlign =
          getParam(value, "max_align").value_or(layout.bitIntMaxAlign);
    } else if (key == vectorKey) {
      layout.vectorMaxAlign =
          getParam(value, "max_align").value_or(layout.vectorMaxAlign);
    } else if (key == vtableKey) {
      layout.relativeVTables = value == "#cir.vtable_kind<relative>";
    } else if (unsigned width = getIntegerKeyWidth(key)) {
      SmallVector<StringRef, 4> aligns = getDense(value);
      uint64_t abi = 0, preferred = 0;
      aligns.front().getAsInteger(10, abi);
      aligns.back().getAsInteger(10, preferred);
      layout.integers.push_back({width, abi / 8, preferred / 8});
    }
    return true;
  });
  return layout;
}

const TargetLayout &TargetLayout::get(DataLayoutSpecAttr spec) {
  static const TargetLayout defaults;
  if (!spec)
    return defaults;
  std::unique_ptr<const TargetLayout> &target =
      static_cast<const DataLayoutSpecStorage *>(spec.getImpl())->target;
  if (!target)
    target = std::make_unique<TargetLayout>(parseTargetLayout(spec));
  return *target;
}

std::string cir::getLLVMDataLayout(DataLayoutSpecAttr spec) {
  std::string layout;
  llvm::raw_string_ostream os(layout);
  // The types come after the rest.
  forEachEntry(spec.getValue(), [&](StringRef key, StringRef value) {
    if (key == endiannessKey) {
      os << (value == "\"little\"" ? "-e" : "-E");
    } else if (key == "\"dlti.mangling_mode\"") {
      os << "-m:" << value.trim('"');
    } else if (key == "\"dlti.function_pointer_alignment\"") {
      StringRef align = value.drop_front(value.find('<') + 1);
      os << (value.contains("true") ? "-Fn" : "-Fi")
         << align.take_while(llvm::isDigit);
    } else if (key == "\"dlti.legal_int_widths\"") {
      StringRef widths = value.drop_front(value.find(':') + 1).drop_back();
      os << "-n"
         << llvm::interleaved(
                llvm::map_range(llvm::split(widths, ','),
                                [](StringRef width) { return width.trim(); }),
                ":");
    } else {
      StringRef letter = llvm::StringSwitch<StringRef>(key)
                             .Case("\"dlti.program_memory_space\"", "P")
                             .Case("\"dlti.global_memory_space\"", "G")
                             .Case("\"dlti.alloca_memory_space\"", "A")
                             .Case("\"dlti.stack_alignment\"", "S")
                             .Default("");
      StringRef number = value.take_until(llvm::isSpace);
      if (!letter.empty() && number != "0")
        os << '-' << letter << number;
    }
    return true;
  });
  forEachEntry(spec.getValue(), [&](StringRef key, StringRef value) {
    if (key.consume_front("!llvm.ptr")) {
      SmallVector<StringRef, 4> parts = getDense(value);
      if (parts.size() == 3)
        parts.push_back(parts[0]);
      os << "-p" << (key.empty() ? "0" : key.trim("<>")) << ':'
         << llvm::interleaved(parts, ":");
    } else if (key == "!llvm.struct<()>" ||
               ((key[0] == 'i' || key[0] == 'f') &&
                llvm::all_of(key.drop_front(), llvm::isDigit))) {
      SmallVector<StringRef, 4> parts = getDense(value);
      if (parts.size() == 2 && parts[0] == parts[1])
        parts.pop_back();
      os << '-' << (key[0] == '!' ? "a" : key) << ':'
         << llvm::interleaved(parts, ":");
    }
    return true;
  });
  return layout.empty() ? layout : layout.substr(1);
}
