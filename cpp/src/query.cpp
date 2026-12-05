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

#include "query.hpp"

using namespace pyflecs;

query::query(std::weak_ptr<world_handle> handle, ecs_query_t* q)
    : mHandle(std::move(handle)), mpRaw(q) {}

query::~query() {
    if (mpRaw != nullptr) {
        if (auto h = mHandle.lock()) {
            if (h->raw != nullptr) {
                ecs_query_fini(mpRaw);
            }
        }
        mpRaw = nullptr;
    }
}

query::query(query&& other) noexcept
    : mHandle(std::move(other.mHandle)), mpRaw(other.mpRaw) {
    other.mpRaw = nullptr;
}

query& query::operator=(query&& other) noexcept {
    if (this != &other) {
        if (mpRaw != nullptr) {
            if (auto h = mHandle.lock()) {
                if (h->raw != nullptr) {
                    ecs_query_fini(mpRaw);
                }
            }
        }
        mHandle = std::move(other.mHandle);
        mpRaw = other.mpRaw;
        other.mpRaw = nullptr;
    }
    return *this;
}

pyflecs::iter query::iter() const {
    auto h = mHandle.lock();
    if (!h || h->raw == nullptr) {
        throw std::runtime_error("Cannot iterate query after world has been destroyed.");
    }
    return pyflecs::iter(ecs_query_iter(h->raw, mpRaw));
}
