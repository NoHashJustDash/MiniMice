// SPDX-License-Identifier: AGPL-3.0-or-later
#pragma once

#include <cassert>
#include <cstddef>
#include <string>
#include <utility>
#include <variant>

namespace mm {

template <class T>
class Result {
   public:
    static Result ok(T value) { return Result(std::in_place_index<0>, std::move(value)); }
    static Result fail(std::string message) {
        return Result(std::in_place_index<1>, Error{std::move(message)});
    }

    [[nodiscard]] explicit operator bool() const noexcept { return data_.index() == 0; }

    [[nodiscard]] T& value() & {
        assert(data_.index() == 0);
        return std::get<0>(data_);
    }

    [[nodiscard]] const T& value() const& {
        assert(data_.index() == 0);
        return std::get<0>(data_);
    }

    [[nodiscard]] T&& value() && {
        assert(data_.index() == 0);
        return std::get<0>(std::move(data_));
    }

    [[nodiscard]] const std::string& error() const {
        assert(data_.index() == 1);
        return std::get<1>(data_).message;
    }

   private:
    struct Error {
        std::string message;
    };

    template <std::size_t Index, class Arg>
    explicit Result(std::in_place_index_t<Index> tag, Arg&& arg)
        : data_(tag, std::forward<Arg>(arg)) {}

    std::variant<T, Error> data_;
};

template <>
class Result<void> {
   public:
    static Result ok() { return Result(); }
    static Result fail(std::string message) { return Result(std::move(message)); }

    [[nodiscard]] explicit operator bool() const noexcept { return ok_; }

    [[nodiscard]] const std::string& error() const {
        assert(!ok_);
        return error_;
    }

   private:
    Result() = default;
    explicit Result(std::string message) : ok_(false), error_(std::move(message)) {}

    bool ok_ = true;
    std::string error_;
};

}  // namespace mm
