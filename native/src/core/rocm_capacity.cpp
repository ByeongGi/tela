#include "core/os.h"

namespace tela::os {

// Pageable copies.
std::size_t currently_pinned_bytes() noexcept { return 0; }
std::size_t host_ram_budget_bytes() noexcept { return host_ram_env_bytes(); }

}
