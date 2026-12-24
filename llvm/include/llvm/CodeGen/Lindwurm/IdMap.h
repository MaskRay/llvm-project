//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Tables and sets of values, operations and blocks, indexed by the number each
// of them has. They cover what a function gains after they were made: a key
// beyond the end reads as the default and grows the table when it is written.
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_CODEGEN_LINDWURM_IDMAP_H
#define LLVM_CODEGEN_LINDWURM_IDMAP_H

#include "llvm/CodeGen/Lindwurm/IR.h"
#include <vector>

namespace llvm::lindwurm {

inline unsigned getId(const Value *V) { return V->Id; }
inline unsigned getId(const Operation *Op) { return Op->Id; }
inline unsigned getId(const Block *B) { return B->Number; }

template <typename T> class IdMap {
  std::vector<T> Data;
  T Default;

public:
  explicit IdMap(unsigned Size = 0, T Default = T())
      : Data(Size, Default), Default(std::move(Default)) {}
  template <typename KeyT> const T &lookup(const KeyT *Key) const {
    unsigned Id = getId(Key);
    return Id < Data.size() ? Data[Id] : Default;
  }
  template <typename KeyT> T &operator[](const KeyT *Key) {
    unsigned Id = getId(Key);
    if (Id >= Data.size())
      Data.resize(std::max<size_t>(Id + 1, Data.size() + Data.size() / 2),
                  Default);
    return Data[Id];
  }
  void reset(unsigned Size) { Data.assign(Size, Default); }
};

// A set that is emptied in constant time.
class IdSet {
  std::vector<unsigned> Stamps;
  unsigned Current = 1;

public:
  explicit IdSet(unsigned Size = 0) : Stamps(Size, 0) {}
  template <typename KeyT> bool contains(const KeyT *Key) const {
    unsigned Id = getId(Key);
    return Id < Stamps.size() && Stamps[Id] == Current;
  }
  // Whether Key is new.
  template <typename KeyT> bool insert(const KeyT *Key) {
    unsigned Id = getId(Key);
    if (Id >= Stamps.size())
      Stamps.resize(std::max<size_t>(Id + 1, Stamps.size() * 3 / 2), 0);
    if (Stamps[Id] == Current)
      return false;
    Stamps[Id] = Current;
    return true;
  }
  template <typename KeyT> bool erase(const KeyT *Key) {
    unsigned Id = getId(Key);
    if (Id >= Stamps.size() || Stamps[Id] != Current)
      return false;
    Stamps[Id] = 0;
    return true;
  }
  void clear() {
    if (++Current != 0)
      return;
    std::fill(Stamps.begin(), Stamps.end(), 0);
    Current = 1;
  }
};

// A map with so few keys, about as many as there are registers, that a scan
// finds one fastest. Iterates in the order of insertion.
template <typename KeyT, typename T> class SmallScanMap {
  using Entry = std::pair<KeyT *, T>;
  SmallVector<Entry, 16> Entries;

public:
  using iterator = Entry *;
  using const_iterator = const Entry *;
  iterator begin() { return Entries.begin(); }
  iterator end() { return Entries.end(); }
  const_iterator begin() const { return Entries.begin(); }
  const_iterator end() const { return Entries.end(); }
  bool empty() const { return Entries.empty(); }
  unsigned size() const { return Entries.size(); }
  iterator find(const KeyT *Key) {
    return find_if(Entries, [&](const Entry &E) { return E.first == Key; });
  }
  const_iterator find(const KeyT *Key) const {
    return find_if(Entries, [&](const Entry &E) { return E.first == Key; });
  }
  bool contains(const KeyT *Key) const { return find(Key) != end(); }
  T lookup(const KeyT *Key) const {
    const_iterator It = find(Key);
    return It == end() ? T() : It->second;
  }
  T &operator[](KeyT *Key) {
    iterator It = find(Key);
    if (It != end())
      return It->second;
    Entries.push_back({Key, T()});
    return Entries.back().second;
  }
  void erase(const KeyT *Key) {
    iterator It = find(Key);
    if (It != end())
      Entries.erase(It);
  }
};

// A set of values in the order of their ids, for sets that are small or
// copied more often than they grow.
class SortedValueSet {
  SmallVector<Value *, 12> Values;

  static bool less(const Value *L, const Value *R) { return L->Id < R->Id; }

public:
  SortedValueSet() = default;
  SortedValueSet(std::initializer_list<Value *> Init) {
    insert(Init.begin(), Init.end());
  }
  auto begin() const { return Values.begin(); }
  auto end() const { return Values.end(); }
  unsigned size() const { return Values.size(); }
  bool empty() const { return Values.empty(); }
  bool contains(const Value *V) const {
    auto It = lower_bound(Values, V, less);
    return It != Values.end() && *It == V;
  }
  // Whether V is new.
  bool insert(Value *V) {
    auto It = lower_bound(Values, V, less);
    if (It != Values.end() && *It == V)
      return false;
    Values.insert(It, V);
    return true;
  }
  template <typename IterT> void insert(IterT Begin, IterT End) {
    for (; Begin != End; ++Begin)
      insert(*Begin);
  }
  void erase(const Value *V) {
    auto It = lower_bound(Values, V, less);
    if (It != Values.end() && *It == V)
      Values.erase(It);
  }
};

} // namespace llvm::lindwurm

#endif
