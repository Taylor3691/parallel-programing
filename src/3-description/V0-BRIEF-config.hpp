#pragma once

#include "V0-BRIEF.hpp"
#include <string>

/**
 * @brief Load BRIEF stage configuration from an INI file.
 * Falls back to default BriefConfig values if file cannot be opened or parsed.
 *
 * @param path Path to the .ini configuration file.
 * @return BriefConfig Populated configuration structure.
 */
BriefConfig load_brief_config(const std::string& path);

/**
 * @brief Save BRIEF stage configuration to an INI file.
 *
 * @param path Target filepath.
 * @param config Configuration to save.
 * @return true if successful, false otherwise.
 */
bool save_brief_config(const std::string& path, const BriefConfig& config);
