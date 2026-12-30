// Copyright Epic authors. All Rights Reserved.
// SPDX-License-Identifier: MIT

#ifndef EPIC_LIB_MODEL_CONFIGJSON_H
#define EPIC_LIB_MODEL_CONFIGJSON_H

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/MathExtras.h"
#include "llvm/Support/MemoryBuffer.h"

#include <cstdint>
#include <optional>
#include <string>

namespace mlir {
namespace epic {

class JsonObject {
public:
  JsonObject(const llvm::json::Value &value, llvm::json::Path path)
      : object(value.getAsObject()), path(path), mapper(value, path) {}

  explicit operator bool() const { return object; }

  template <typename T> bool map(StringLiteral key, T &out) {
    known.push_back(key);
    return mapper.map(key, out);
  }

  bool map(StringLiteral key, int32_t &out) {
    int64_t value;
    if (!map(key, value))
      return false;
    if (!llvm::isInt<32>(value)) {
      path.field(key).report("expected a 32-bit integer");
      return false;
    }
    out = static_cast<int32_t>(value);
    return true;
  }

  template <typename T> bool map(StringLiteral key, std::optional<T> &out) {
    if (!object->get(key))
      return true;
    return map(key, out.emplace());
  }

  template <typename T> bool mapOptional(StringLiteral key, T &out) {
    return !object->get(key) || map(key, out);
  }

  template <typename Read> bool mapArray(StringLiteral key, Read read) {
    known.push_back(key);
    auto at = path.field(key);
    const auto *array = object->getArray(key);
    if (!array) {
      at.report("expected array");
      return false;
    }
    for (auto [idx, value] : llvm::enumerate(*array))
      if (!read(value, at.index(idx)))
        return false;
    return true;
  }

  template <typename Read> bool mapObject(StringLiteral key, Read read) {
    known.push_back(key);
    const auto *value = object->get(key);
    if (!value) {
      path.field(key).report("missing value");
      return false;
    }
    JsonObject nested(*value, path.field(key));
    return nested && read(nested) && nested.finish();
  }

  template <typename Read> bool mapOptionalObject(StringLiteral key, Read read) {
    return !object->get(key) || mapObject(key, read);
  }

  bool finish() const {
    for (const auto &entry : *object) {
      StringRef key = entry.first;
      if (key == "comment" || llvm::is_contained(known, key))
        continue;
      path.field(key).report("unknown key");
      return false;
    }
    return true;
  }

private:
  const llvm::json::Object *object;
  llvm::json::Path path;
  llvm::json::ObjectMapper mapper;
  SmallVector<StringRef> known;
};

template <typename Read> llvm::Error readJsonFile(StringRef path, Read read) {
  llvm::ErrorOr<std::unique_ptr<llvm::MemoryBuffer>> buffer = llvm::MemoryBuffer::getFile(path);
  if (!buffer)
    return llvm::createStringError("cannot be read: " + buffer.getError().message());
  llvm::Expected<llvm::json::Value> parsed = llvm::json::parse((*buffer)->getBuffer());
  if (!parsed)
    return llvm::createStringError("is not valid JSON: " + llvm::toString(parsed.takeError()));
  llvm::json::Path::Root root;
  JsonObject object(*parsed, root);
  if (!object || !read(object) || !object.finish())
    return llvm::createStringError("is malformed: " + llvm::toString(root.getError()));
  return llvm::Error::success();
}
}
}

#endif
