#pragma once

#include "V0-homography.hpp"
#include <string>

/**
 * @brief Load Homography stage configuration from an INI file.
 * Falls back to default HomographyConfig values if file cannot be opened or parsed.
 *
 * @param path Path to the .ini configuration file.
 * @return HomographyConfig Populated configuration structure.
 */
HomographyConfig load_homography_config(const std::string& path);

/**
 * @brief Save Homography stage configuration to an INI file.
 *
 * @param path Target filepath.
 * @param config Configuration to save.
 * @return true if successful, false otherwise.
 */
bool save_homography_config(const std::string& path, const HomographyConfig& config);

