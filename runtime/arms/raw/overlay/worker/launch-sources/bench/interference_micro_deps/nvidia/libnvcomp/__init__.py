# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NvidiaProprietary
#
# NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
# property and proprietary rights in and to this material, related
# documentation and any modifications thereto. Any use, reproduction,
# disclosure or distribution of this material and related documentation
# without an express license agreement from NVIDIA CORPORATION or
# its affiliates is strictly prohibited.

# we need to have that defined and accessible before any other nvcomp import

from nvidia.libnvcomp.load import load_library

__cuda_version__ = '13'
__version__ = '6.0.0.12'

__all__ = ["__version__", "__cuda_version__", "load_library"]
