/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <gtest/gtest.h>
#include <mslk/utils/tuning_cache.cuh>

#include <cstdlib>
#include <optional>
#include <string>

namespace mslk {
namespace {

class AutotuneEnvTest : public ::testing::Test {
 protected:
  void SetUp() override {
    if (const char* value = std::getenv("MSLK_AUTOTUNE_ENABLE")) {
      saved_ = value;
    }
  }

  void TearDown() override {
    if (saved_) {
      setenv("MSLK_AUTOTUNE_ENABLE", saved_->c_str(), 1);
    } else {
      unsetenv("MSLK_AUTOTUNE_ENABLE");
    }
  }

  void set(const char* value) {
    ASSERT_EQ(setenv("MSLK_AUTOTUNE_ENABLE", value, 1), 0);
  }

 private:
  std::optional<std::string> saved_;
};

TEST_F(AutotuneEnvTest, UnsetAndBlankPreserveHeuristics) {
  ASSERT_EQ(unsetenv("MSLK_AUTOTUNE_ENABLE"), 0);
  EXPECT_FALSE(autotune_enabled());
  for (const char* value : {"", " ", "\t\n\r\v\f"}) {
    SCOPED_TRACE(value);
    set(value);
    EXPECT_FALSE(autotune_enabled());
  }
}

TEST_F(AutotuneEnvTest, AcceptsEnabledValues) {
  for (const char* value : {"1", "true", "yes", "on", "TRUE", " \tYeS\n "}) {
    SCOPED_TRACE(value);
    set(value);
    EXPECT_TRUE(autotune_enabled());
  }
}

TEST_F(AutotuneEnvTest, AcceptsDisabledValues) {
  for (const char* value : {"0", "false", "no", "off", "FALSE", " \tOff\n "}) {
    SCOPED_TRACE(value);
    set(value);
    EXPECT_FALSE(autotune_enabled());
  }
}

TEST_F(AutotuneEnvTest, RejectsInvalidValues) {
  for (const char* value : {"2", "-1", "enabled", "true false", "1.0"}) {
    SCOPED_TRACE(value);
    set(value);
    EXPECT_THROW(autotune_enabled(), c10::Error);
  }
}

TEST_F(AutotuneEnvTest, RereadsEachCall) {
  set("1");
  EXPECT_TRUE(autotune_enabled());
  set("0");
  EXPECT_FALSE(autotune_enabled());
  set("on");
  EXPECT_TRUE(autotune_enabled());
  ASSERT_EQ(unsetenv("MSLK_AUTOTUNE_ENABLE"), 0);
  EXPECT_FALSE(autotune_enabled());
}

} // namespace
} // namespace mslk
