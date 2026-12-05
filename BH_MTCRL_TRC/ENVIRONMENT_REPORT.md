# Actual Environment Probe
{
  "python": "3.9.13 (main, Aug 25 2022, 23:51:50) [MSC v.1916 64 bit (AMD64)]",
  "executable": "D:\\Anconda\\python.exe",
  "platform": "Windows-10-10.0.26200-SP0",
  "cpu_logical": 24,
  "ssl": "OpenSSL 1.1.1q  5 Jul 2022",
  "sumo_home": "D:\\SUMO\\sumo-1.23.1",
  "disk": {
    "total": 2000381014016,
    "used": 886341263360,
    "free": 1114039750656
  },
  "packages": {
    "numpy": {
      "available": true,
      "version": "1.26.4"
    },
    "pandas": {
      "available": true,
      "version": "2.3.3"
    },
    "scipy": {
      "available": true,
      "version": "1.11.4"
    },
    "torch": {
      "available": true,
      "version": "2.1.1+cpu"
    },
    "pyarrow": {
      "available": true,
      "version": "21.0.0"
    },
    "yaml": {
      "available": true,
      "version": "6.0"
    },
    "traci": {
      "available": true,
      "version": "unknown"
    },
    "sumolib": {
      "available": true,
      "version": "unknown"
    },
    "libsumo": {
      "available": false,
      "error": "No module named 'libsumo'"
    },
    "sklearn": {
      "available": true,
      "version": "1.0.2"
    },
    "statsmodels": {
      "available": true,
      "version": "0.13.2"
    }
  },
  "cuda_available": false,
  "torch_cuda": null,
  "ram_bytes": 42253246464,
  "sumo_version": "Eclipse SUMO sumo Version 1.23.1\n Build features: Windows-10.0.17763 AMD64 MSVC 19.29.30133.0 Release FMI Proj GUI FMT Intl SWIG Eigen\n Copyright (C) 2001-2025 German Aerospace Center (DLR) and others; https://sumo.dlr.de\n\nEclipse SUMO sumo Version 1.23.1 is part of SUMO.\nThis program and the accompanying materials\nare made available under the terms of the Eclipse Public License v2.0\nwhich accompanies this distribution, and is available at\nhttp://www.eclipse.org/legal/epl-v20.html\nThis program may also be made available under the following Secondary\nLicenses when the conditions for such availability set forth in the Eclipse\nPublic License 2.0 are satisfied: GNU General Public License, version 2\nor later which is available at\nhttps://www.gnu.org/licenses/old-licenses/gpl-2.0-standalone.html\nSPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later\n"
}
SSL works after adding Conda Library/bin to PATH. This does not prove pip registry access or successful fresh dependency resolution. Existing base Conda tested, not a clean install. Linux and GPU not verified. Other user research processes were observed and left untouched.
