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

#pragma once

#include "flecs.h"
#include <stdexcept>
#include <string>
#include <vector>

namespace pyflecs {

    /**
     * Wraps the entity type (ecs_type_t).
     */
    class type final {
    public:
        type(ecs_world_t* world, const ecs_type_t* t)
            : mpWorld(world), mpRaw(t) {}

        size_t length() const {
            if (mpRaw == nullptr) {
                return 0;
            }
            return static_cast<size_t>(mpRaw->count);
        }

        std::string string() const {
            if (mpRaw == nullptr) {
                return std::string();
            }
            char* data = ecs_type_str(mpWorld, mpRaw);
            if (data == nullptr) {
                return std::string();
            }
            std::string result(data);
            ecs_os_free(data);
            return result;
        }

        std::vector<ecs_id_t> ids() const {
            std::vector<ecs_id_t> out;
            if (mpRaw == nullptr || mpRaw->count <= 0) {
                return out;
            }
            out.assign(mpRaw->array, mpRaw->array + mpRaw->count);
            return out;
        }

    private:
        ecs_world_t* mpWorld;
        const ecs_type_t* mpRaw;
    };

    /**
     * Approximates the flecs C++ class interface for an entity.
     */
    class entity final {
    public:
        entity(ecs_world_t* world, const ecs_entity_t e);
        ~entity();

        bool is_alive() const {
            return ecs_is_alive(mpWorld, mRaw);
        }

        bool is_valid() const {
            return ecs_is_valid(mpWorld, mRaw);
        }

        void destruct() {
            ecs_delete(mpWorld, mRaw);
        }

        void clear() {
            ecs_clear(mpWorld, mRaw);
        }

        std::string name() const {
            const char* result = ecs_get_name(mpWorld, mRaw);
            return result != nullptr ? std::string(result) : std::string();
        }

        void set_name(const std::string& new_name) {
            ecs_set_name(mpWorld, mRaw, new_name.empty() ? nullptr : new_name.c_str());
        }

        std::string symbol() const {
            const char* result = ecs_get_symbol(mpWorld, mRaw);
            return result != nullptr ? std::string(result) : std::string();
        }

        ecs_entity_t raw() const {
            return mRaw;
        }

        void add(const entity& c) {
            ecs_add_id(mpWorld, mRaw, c.raw());
        }

        void add_id(ecs_id_t eid) {
            ecs_add_id(mpWorld, mRaw, eid);
        }

        void set(const entity& c, size_t size, const void* bytes) {
            ecs_set_id(mpWorld, mRaw, c.raw(), size, bytes);
        }

        void* ensure(const entity& c) {
            return ecs_ensure_id(mpWorld, mRaw, c.raw(), c.size());
        }

        void modified(const entity& c) {
            ecs_modified_id(mpWorld, mRaw, c.raw());
        }

        const void* get(const entity& c) const {
            return ecs_get_id(mpWorld, mRaw, c.raw());
        }

        void* get_mut(const entity& c) {
            return ecs_get_mut_id(mpWorld, mRaw, c.raw());
        }

        void remove(const entity& c) {
            ecs_remove_id(mpWorld, mRaw, c.raw());
        }

        void remove_id(ecs_id_t eid) {
            ecs_remove_id(mpWorld, mRaw, eid);
        }

        bool has(const entity& c) const {
            return ecs_has_id(mpWorld, mRaw, c.raw());
        }

        bool has_id(ecs_id_t eid) const {
            return ecs_has_id(mpWorld, mRaw, eid);
        }

        // Pairs
        void add_pair(const entity& first, const entity& second) {
            ecs_add_pair(mpWorld, mRaw, first.raw(), second.raw());
        }

        void remove_pair(const entity& first, const entity& second) {
            ecs_remove_pair(mpWorld, mRaw, first.raw(), second.raw());
        }

        bool has_pair(const entity& first, const entity& second) const {
            return ecs_has_pair(mpWorld, mRaw, first.raw(), second.raw());
        }

        void set_pair(const entity& first, const entity& second, size_t size, const void* bytes) {
            ecs_set_id(mpWorld, mRaw, ecs_pair(first.raw(), second.raw()), size, bytes);
        }

        const void* get_pair(const entity& first, const entity& second) const {
            return ecs_get_id(mpWorld, mRaw, ecs_pair(first.raw(), second.raw()));
        }

        void* ensure_pair(const entity& first, const entity& second) {
            uint32_t sz = first.size();
            if (sz == 0) sz = second.size();
            return ecs_ensure_id(mpWorld, mRaw, ecs_pair(first.raw(), second.raw()), sz);
        }

        void modified_pair(const entity& first, const entity& second) {
            ecs_modified_id(mpWorld, mRaw, ecs_pair(first.raw(), second.raw()));
        }

        entity target(const entity& first, int32_t index = 0) const {
            return entity(mpWorld, ecs_get_target(mpWorld, mRaw, first.raw(), index));
        }

        uint32_t size() const {
            const EcsComponent* c = ecs_get(mpWorld, mRaw, EcsComponent);
            if (c == nullptr) {
                return 0;
            }
            return static_cast<uint32_t>(c->size);
        }

        // Hierarchies
        std::string path(const std::string& sep = ".", const std::string& prefix = "") const {
            char* data = ecs_get_path_w_sep(
                mpWorld, 0, mRaw,
                sep.c_str(),
                prefix.empty() ? "" : prefix.c_str());
            if (data == nullptr) {
                return std::string();
            }
            std::string result(data);
            ecs_os_free(data);
            return result;
        }

        void add_child(const entity& child) {
            ecs_add_pair(mpWorld, child.raw(), EcsChildOf, mRaw);
        }

        void child_of(const entity& parent) {
            ecs_add_pair(mpWorld, mRaw, EcsChildOf, parent.raw());
        }

        entity parent() const {
            return entity(mpWorld, ecs_get_parent(mpWorld, mRaw));
        }

        entity lookup(const std::string& name) const {
            return entity(mpWorld, ecs_lookup_path_w_sep(
                mpWorld, mRaw, name.c_str(), ".", nullptr, false));
        }

        // Instancing / Prefabs
        void is_a(const entity& base) {
            ecs_add_pair(mpWorld, mRaw, EcsIsA, base.raw());
        }

        void auto_override(const entity& comp) {
            ecs_auto_override_id(mpWorld, mRaw, comp.raw());
        }

        // Enable / Disable
        void enable() {
            ecs_enable(mpWorld, mRaw, true);
        }

        void disable() {
            ecs_enable(mpWorld, mRaw, false);
        }

        bool enabled() const {
            return !ecs_has_id(mpWorld, mRaw, EcsDisabled);
        }

        void enable_component(const entity& comp) {
            ecs_enable_id(mpWorld, mRaw, comp.raw(), true);
        }

        void disable_component(const entity& comp) {
            ecs_enable_id(mpWorld, mRaw, comp.raw(), false);
        }

        bool is_enabled_component(const entity& comp) const {
            return ecs_is_enabled_id(mpWorld, mRaw, comp.raw());
        }

        // Cloning
        entity clone(bool copy_value = true) const {
            return entity(mpWorld, ecs_clone(mpWorld, 0, mRaw, copy_value));
        }

        // Type
        pyflecs::type type() const {
            return pyflecs::type(mpWorld, ecs_get_type(mpWorld, mRaw));
        }

        // JSON serialization
        std::string to_json() const {
            char* data = ecs_entity_to_json(mpWorld, mRaw, nullptr);
            if (data == nullptr) {
                return std::string();
            }
            std::string result(data);
            ecs_os_free(data);
            return result;
        }

        void from_json(const std::string& json) {
            const char* res = ecs_entity_from_json(mpWorld, mRaw, json.c_str(), nullptr);
            if (res == nullptr) {
                throw std::runtime_error("Failed to deserialize entity from JSON.");
            }
        }

        ecs_world_t* world() const {
            return mpWorld;
        }

    private:
        ecs_world_t* mpWorld;
        ecs_entity_t mRaw;
    };

    /**
     * Wraps an ecs_id_t which can be an entity, component, tag, or pair.
     */
    class id final {
    public:
        id(ecs_world_t* world, ecs_id_t eid)
            : mpWorld(world), mRaw(eid) {}

        bool is_pair() const {
            return ecs_id_is_pair(mRaw);
        }

        bool is_wildcard() const {
            return ecs_id_is_wildcard(mRaw);
        }

        pyflecs::entity first() const {
            return pyflecs::entity(mpWorld, ecs_pair_first(mpWorld, mRaw));
        }

        pyflecs::entity second() const {
            return pyflecs::entity(mpWorld, ecs_pair_second(mpWorld, mRaw));
        }

        // Backwards-compatible aliases
        pyflecs::entity relation() const {
            return first();
        }

        pyflecs::entity object() const {
            return second();
        }

        pyflecs::entity as_entity() const {
            return pyflecs::entity(mpWorld, mRaw);
        }

        std::string string() const {
            char* data = ecs_id_str(mpWorld, mRaw);
            if (data == nullptr) {
                return std::string();
            }
            std::string result(data);
            ecs_os_free(data);
            return result;
        }

        ecs_id_t raw() const {
            return mRaw;
        }

    private:
        ecs_world_t* mpWorld;
        ecs_id_t mRaw;
    };

    /**
     * Bulk entity creation builder wrapping ecs_bulk_init().
     */
    class bulk_entity_builder final {
    public:
        bulk_entity_builder(ecs_world_t* pWorld, int32_t count);
        void add(ecs_id_t eid, void* data);
        void add_tag(ecs_id_t eid);
        std::vector<pyflecs::entity> build();
        std::vector<ecs_entity_t> build_ids();

        int32_t count() const {
            return mDesc.count;
        }

    private:
        ecs_world_t* mpWorld;
        ecs_bulk_desc_t mDesc;
        std::vector<void*> mData;
    };

} // namespace pyflecs
