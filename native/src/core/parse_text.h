#pragma once

#include <cctype>
#include <filesystem>
#include <string>
#include <string_view>

namespace tela::parse {

inline std::string ascii_lower(std::string_view text) {
  std::string out(text);
  for (char& ch : out) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
  return out;
}

inline std::string_view trim(std::string_view text) noexcept {
  constexpr std::string_view k_blanks = " \t\r\n";
  const std::size_t first = text.find_first_not_of(k_blanks);
  return first == std::string_view::npos ? "" : text.substr(first, text.find_last_not_of(k_blanks) - first + 1);
}

inline std::filesystem::path path_from_utf8(std::string_view s) {
  return std::filesystem::path(std::u8string_view(reinterpret_cast<const char8_t*>(s.data()), s.size()));
}

inline std::string utf8_from_path(const std::filesystem::path& p) {
  const std::u8string u8 = p.u8string();
  return std::string(reinterpret_cast<const char*>(u8.data()), u8.size());
}

}
