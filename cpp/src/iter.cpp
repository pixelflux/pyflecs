/* Copyright (c) 2022 Pixel Flux
 *
 * Permission is hereby granted, free of charge, to any person obtaining
 * a copy of this software and associated documentation files (the
 * "Software"), to deal in the Software without restriction, including
 * without limitation the rights to use, copy, modify, merge, publish,
 * distribute, sublicense, and/or sell copies of the Software, and to
 * permit persons to whom the Software is furnished to do so, subject to
 * the following conditions:
 *
 * The above copyright notice and this permission notice shall be
 * included in all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
 * EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
 * MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.
 * IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY
 * CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT,
 * TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE
 * SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
 */

#include "iter.hpp"

using namespace pyflecs;

iter::iter(ecs_iter_t it)
    : mOwned(it), mpIter(&mOwned), mOwning(true), mFinished(false) {}

iter::iter(ecs_iter_t* borrowed)
    : mpIter(borrowed), mOwning(false), mFinished(false) {}

iter::~iter() {
    fini();
}

iter::iter(iter&& other) noexcept
    : mOwned(other.mOwned),
      mpIter(other.mOwning ? &mOwned : other.mpIter),
      mOwning(other.mOwning),
      mFinished(other.mFinished) {
    other.mOwning = false;
    other.mFinished = true;
    other.mpIter = nullptr;
}

iter& iter::operator=(iter&& other) noexcept {
    if (this != &other) {
        fini();
        mOwned = other.mOwned;
        mOwning = other.mOwning;
        mFinished = other.mFinished;
        mpIter = mOwning ? &mOwned : other.mpIter;
        other.mOwning = false;
        other.mFinished = true;
        other.mpIter = nullptr;
    }
    return *this;
}

bool iter::next() {
    if (mFinished || mpIter == nullptr) {
        return false;
    }
    bool has_next = ecs_iter_next(mpIter);
    if (!has_next) {
        mFinished = true;
    }
    return has_next;
}

void iter::fini() {
    if (mOwning && !mFinished && mpIter != nullptr) {
        ecs_iter_fini(mpIter);
        mFinished = true;
    }
}

void iter::skip() {
    if (mpIter != nullptr) {
        ecs_iter_skip(mpIter);
    }
}

void* iter::get_field_data(int8_t idx) const {
    if (mpIter == nullptr || !ecs_field_is_set(mpIter, idx)) {
        return nullptr;
    }
    size_t sz = ecs_field_size(mpIter, idx);
    if (sz == 0) {
        return nullptr;
    }
    return ecs_field_w_size(mpIter, sz, idx);
}
