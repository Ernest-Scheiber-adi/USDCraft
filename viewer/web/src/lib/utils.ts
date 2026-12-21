// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//
// SPDX-License-Identifier: Apache-2.0

import { clsx, type ClassValue } from "clsx";
import { twMerge } from "tailwind-merge";

export function cn(...inputs: ClassValue[]): string {
  return twMerge(clsx(inputs));
}

/** Display label of a recorded authoring harness; null when the record carries none. */
export function agentHarnessLabel(
  harness: "codex" | "claude" | "copilot" | "provider" | null | undefined,
): string | null {
  if (harness === "provider") return "Provider";
  if (harness === "codex") return "Codex";
  if (harness === "claude") return "Claude Code";
  if (harness === "copilot") return "GitHub Copilot";
  return null;
}
