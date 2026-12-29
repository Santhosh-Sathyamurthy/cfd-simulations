/**
 * @file cli.hpp
 * @brief `--key=value` command-line parsing shared by the programs in `apps/`.
 */
#pragma once

#include <cstddef>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace cli {

/// Parsed options: key without the leading dashes, and its value.
using Options = std::map<std::string, std::string>;

/// Parse `--key=value` arguments. Unknown keys and malformed arguments are errors.
inline Options parse_options(const std::vector<std::string> &args,
                             const std::set<std::string> &allowed) {
    Options options;
    for (const std::string &arg : args) {
        const std::size_t eq = arg.find('=');
        if (!arg.starts_with("--") || eq == std::string::npos) {
            throw std::invalid_argument("expected --key=value, got '" + arg + "'");
        }
        const std::string key = arg.substr(2, eq - 2);
        if (!allowed.contains(key)) {
            throw std::invalid_argument("unknown option '--" + key + "'");
        }
        options[key] = arg.substr(eq + 1);
    }
    return options;
}

/// Value of `key`, or `fallback` when it was not given.
// The key and the default are both strings, but a swapped call would be obvious at the call site.
// NOLINTNEXTLINE(bugprone-easily-swappable-parameters)
inline std::string get(const Options &options, const std::string &key,
                       const std::string &fallback) {
    const auto found = options.find(key);
    return found != options.end() ? found->second : fallback;
}

} // namespace cli
