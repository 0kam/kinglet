# Written with Claude (Anthropic) under the author's direction; see paper/README.md.
# SPDX-License-Identifier: Apache-2.0
cmake_minimum_required(VERSION 3.20.0)
find_package(Zephyr REQUIRED HINTS $ENV{ZEPHYR_BASE})
project(kinglet_xiao LANGUAGES C)
target_sources(app PRIVATE src/main.c)
