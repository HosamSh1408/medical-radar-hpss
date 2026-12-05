"""Complete digitized bedside clinical annotations from ``beltrao_data/annotations.pdf``.

Transcribed directly from the high-DPI rasterized Supplementary Table 1 (patient
demographics, p. 2) and Supplementary Tables 2a--2d (session protocols, interventions,
and transients for all 36 sessions ``1.1``--``12.3``, pp. 3--6) of Beltrao et al.
(2022). Provides deterministic parsing, protocol-parity checks against
``paper_workspace/src/protocols.py``, window-level fractional event overlaps, and
discrete clinical RBM/intervention episode extraction.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

import numpy as np

# ---------------------------------------------------------------------------
# Supplementary Table 1 (p. 2): Patient demographics & clinical diagnoses
# ---------------------------------------------------------------------------
PATIENT_DEMOGRAPHICS: dict[int, dict[str, Any]] = {
    1: {
        "sex": "m",
        "gestation_age_weeks": 28,
        "gestation_weight_g": 1495,
        "gestation_length_cm": 40,
        "age_at_measurement_days": "63 +- 1",
        "body_weight_at_measurement_g": 2650,
        "body_length_cm": 47,
        "measurements": 3,
        "duration_min": 25,
        "diagnoses": ["respiratory_distress_syndrome", "apnea_bradycardia_syndrome"],
    },
    2: {
        "sex": "f",
        "gestation_age_weeks": 28,
        "gestation_weight_g": 1250,
        "gestation_length_cm": 38,
        "age_at_measurement_days": "63 +- 1",
        "body_weight_at_measurement_g": 2618,
        "body_length_cm": 47,
        "measurements": 3,
        "duration_min": 25,
        "diagnoses": ["respiratory_distress_syndrome", "apnea_bradycardia_syndrome"],
    },
    3: {
        "sex": "m",
        "gestation_age_weeks": 36,
        "gestation_weight_g": 2080,
        "gestation_length_cm": 45,
        "age_at_measurement_days": "10 +- 1",
        "body_weight_at_measurement_g": 2165,  # printed as 2165 across cols 03-12 in Table 1
        "body_length_cm": 46,
        "measurements": 3,
        "duration_min": 25,
        "diagnoses": [],
    },
    4: {
        "sex": "m",
        "gestation_age_weeks": 32,
        "gestation_weight_g": 1990,
        "gestation_length_cm": 46,
        "age_at_measurement_days": "9 +- 2",
        "body_weight_at_measurement_g": 2165,
        "body_length_cm": 46,
        "measurements": 3,
        "duration_min": 25,
        "diagnoses": ["apnea_bradycardia_syndrome"],
    },
    5: {
        "sex": "m",
        "gestation_age_weeks": 28,
        "gestation_weight_g": 850,
        "gestation_length_cm": 36,
        "age_at_measurement_days": "91 +- 1",
        "body_weight_at_measurement_g": 2165,
        "body_length_cm": None,
        "measurements": 3,
        "duration_min": 25,
        "diagnoses": ["respiratory_distress_syndrome", "apnea_bradycardia_syndrome"],
    },
    6: {
        "sex": "m",
        "gestation_age_weeks": 28,
        "gestation_weight_g": 760,
        "gestation_length_cm": 35,
        "age_at_measurement_days": "91 +- 1",
        "body_weight_at_measurement_g": 2165,
        "body_length_cm": None,
        "measurements": 3,
        "duration_min": 25,
        "diagnoses": ["respiratory_distress_syndrome", "apnea_bradycardia_syndrome"],
    },
    7: {
        "sex": "m",
        "gestation_age_weeks": 34,
        "gestation_weight_g": 2430,
        "gestation_length_cm": 48,
        "age_at_measurement_days": "14 +- 1",
        "body_weight_at_measurement_g": 2165,
        "body_length_cm": 50,
        "measurements": 3,
        "duration_min": 25,
        "diagnoses": ["respiratory_distress_syndrome", "apnea_bradycardia_syndrome"],
    },
    8: {
        "sex": "f",
        "gestation_age_weeks": 34,
        "gestation_weight_g": 2210,
        "gestation_length_cm": 48,
        "age_at_measurement_days": "14 +- 1",
        "body_weight_at_measurement_g": 2165,
        "body_length_cm": 50,
        "measurements": 3,
        "duration_min": 25,
        "diagnoses": ["apnea_bradycardia_syndrome", "respiratory_adaptive_disorder"],
    },
    9: {
        "sex": "m",
        "gestation_age_weeks": 35,
        "gestation_weight_g": 1490,
        "gestation_length_cm": 37,
        "age_at_measurement_days": "18 +- 2",
        "body_weight_at_measurement_g": 2165,
        "body_length_cm": 45,
        "measurements": 3,
        "duration_min": 25,
        "diagnoses": ["apnea_bradycardia_syndrome", "respiratory_adaptive_disorder"],
    },
    10: {
        "sex": "f",
        "gestation_age_weeks": 26,
        "gestation_weight_g": 990,
        "gestation_length_cm": 34,
        "age_at_measurement_days": "50 +- 2",
        "body_weight_at_measurement_g": 2165,
        "body_length_cm": None,
        "measurements": 3,
        "duration_min": 25,
        "diagnoses": [
            "respiratory_distress_syndrome",
            "apnea_bradycardia_syndrome",
            "bronchopulmonary_dysplasia",
        ],
    },
    11: {
        "sex": "m",
        "gestation_age_weeks": 27,
        "gestation_weight_g": 1145,
        "gestation_length_cm": 38,
        "age_at_measurement_days": "52 +- 1",
        "body_weight_at_measurement_g": 2165,
        "body_length_cm": 45,
        "measurements": 3,
        "duration_min": 25,
        "diagnoses": [
            "respiratory_distress_syndrome",
            "apnea_bradycardia_syndrome",
            "bronchopulmonary_dysplasia",
        ],
    },
    12: {
        "sex": "m",
        "gestation_age_weeks": 30,
        "gestation_weight_g": 1940,
        "gestation_length_cm": 41,
        "age_at_measurement_days": "28 +- 1",
        "body_weight_at_measurement_g": 2165,
        "body_length_cm": 50,
        "measurements": 3,
        "duration_min": 25,
        "diagnoses": ["apnea_bradycardia_syndrome", "respiratory_adaptive_disorder"],
    },
}

# ---------------------------------------------------------------------------
# Supplementary Tables 2a-2d (pp. 3-6): Session protocols, interventions & transients
# ---------------------------------------------------------------------------
CLINICAL_PROTOCOLS: dict[str, dict[str, Any]] = {
    "1.1": {
        "co_bedding": True,
        "position": "supine",
        "lid": "half-opened",
        "interventions": [
            "12:34-13:25: nurse at sibling",
            "17:39-18:33: mother at sibling",
            "21:30-22:01: mother at patient",
        ],
        "transients": [
            "03:17-09:07: hiccups",
            "24:02-25:00: crying",
        ],
        "continuous_notes": [],
    },
    "1.2": {
        "co_bedding": True,
        "position": "prone",
        "lid": "half-opened",
        "interventions": [
            "06:26-06:49 nurse at patient",
        ],
        "transients": [
            "04:05-04:26: unsettled",
            "07:00-08:00: unsettled",
            "11:39-12:00: grunting",
            "14:35-15:13: movement",
            "17:57-18:15: movement",
        ],
        "continuous_notes": [],
    },
    "1.3": {
        "co_bedding": True,
        "position": "supine",
        "lid": "half-opened",
        "interventions": [
            "18:17-19:00: mother at patient",
        ],
        "transients": [
            "09:12-10:20: movement / yawn",
            "11:50-12:35: movement",
            "14:50-16:30: movement",
            "22:20-24:42: grunting/movement",
        ],
        "continuous_notes": [],
    },
    "2.1": {
        "co_bedding": True,
        "position": "supine",
        "lid": "half-opened",
        "interventions": [
            "20:00-20:35: nurse at bed",
        ],
        "transients": [
            "02:48-03:20 sibling unsettled",
            "06:15-07:40 unsettled",
            "08:28-10:50 movement/grunting",
            "11:39-12:00 sibling movement",
            "14:00-14:45: grunting / movement",
            "15:30-15:35: grunting",
            "17:00-18:00: sibling crying",
            "24:00-25:00: yawn",
        ],
        "continuous_notes": [],
    },
    "2.2": {
        "co_bedding": True,
        "position": "supine",
        "lid": "half-opened",
        "interventions": [
            "16:25-25:00: nurses present in room",
        ],
        "transients": [
            "02:20-03:25: movement full body",
            "03:25-05:47: movement hand",
            "06:23-07:50: movement / yawn",
            "09:28: pulls cables",
            "10:07-11:50: movement",
            "13:31-14:29: movement hand",
            "18:12-22:35: movement hand",
        ],
        "continuous_notes": [],
    },
    "2.3": {
        "co_bedding": True,
        "position": "supine",
        "lid": "half-opened",
        "interventions": [
            "05:06-05:30: mother at patient",
        ],
        "transients": [
            "03:14-04:00: unsettled",
            "07:00-07:30: movement / yawn",
            "09:00-10:00: unsettled",
            "10:48-13:00: unsettled",
            "14:00-16:30: unsettled",
            "18:17-19:05: unsettled",
            "23:04-23:58: unsettled",
            "24:28-25:00: yawn",
        ],
        "continuous_notes": [],
    },
    "3.1": {
        "co_bedding": False,
        "position": "prone",
        "lid": "closed",
        "interventions": [
            "04:40-05:10: nurse at bed",
        ],
        "transients": [
            "07:00-08:00: movement",
            "10:10-11:05: movement/yawn",
            "16:54-17:26: unsettled",
            "18:38-19:00: movement hand",
            "19:08-19:30: movement/yawn",
            "21:30-22:07: movement/yawn",
        ],
        "continuous_notes": [],
    },
    "3.2": {
        "co_bedding": True,
        "position": "prone",
        "lid": "closed",
        "interventions": [],
        "transients": [
            "03:50-04:05: sibling movement",
            "08:30-09:15: movement/yawn",
            "09:40-10:40: sibling movement",
            "11:06-11:28: movement/yawn",
            "12:18-12:58: sibling movement",
            "18:13-18:33: movement",
            "19:46-20:07: movement/grunting",
            "21:48-22:05: movement",
        ],
        "continuous_notes": [],
    },
    "3.3": {
        "co_bedding": True,
        "position": "side",
        "lid": "closed",
        "interventions": [],
        "transients": [
            "02:47-03:13: movement hand",
            "04:03-04:29: sibling movement",
            "06:47-07:26: unsettled",
            "09:44-10:47: sibling movement",
            "11:07-11:26: movement/yawn",
            "13:24-16:27: sibling movement",
            "20:07-20:39: sibling movement",
            "21:47-22:23: movement",
            "22:45-25:00: sibling movement",
        ],
        "continuous_notes": [],
    },
    "4.1": {
        "co_bedding": False,
        "position": "supine",
        "lid": "closed",
        "interventions": [],
        "transients": [
            "03:00-03:10: movement/yawn",
            "15:10-15:40: unsettled",
            "16:32-16:42: twitch",
            "18:52-19:00: movement",
            "19:43-21:27: movement/grunting",
            "23:28-23:57: movement",
            "24:04-25:00: twitch",
        ],
        "continuous_notes": [],
    },
    "4.2": {
        "co_bedding": False,
        "position": "supine",
        "lid": "closed",
        "interventions": [
            "02:54: nurse walks along the bed",
            "06:52: nurse walks along the bed",
            "07:39-08:13: nurse at the bed",
            "09:31: nurse walks along the bed",
            "13:10: nurse walks along the bed",
            "15:50: nurse walks along the bed",
            "17:28: nurse walks along the bed",
            "20:40: nurse at the bed",
        ],
        "transients": [
            "03:27-05:03: movement",
            "06:00-06:30: hands movement",
        ],
        "continuous_notes": [],
    },
    "4.3": {
        "co_bedding": False,
        "position": "prone",
        "lid": "closed",
        "interventions": [
            "01:07: nurse walks along the bed",
            "05:13: nurse walks along the bed",
            "06:03: nurse walks along the bed",
        ],
        "transients": [
            "03:36: grunting",
            "05:35-05:50: yawn / movement",
            "07:34-07:58: movement",
            "09:00-09:30: yawn/movement",
            "09:37-11:43: unsettled",
            "12:21-13:20: movement hand",
            "13:20-14:10: movement",
            "15:20-15:40: movement head",
            "16:25-19:00: movement hand",
            "21:00-24:24: movement",
        ],
        "continuous_notes": [],
    },
    "5.1": {
        "co_bedding": False,
        "position": "supine",
        "lid": "closed",
        "interventions": [
            "20:47-25:00: four nurses present in the room",
        ],
        "transients": [
            "04:23-06:28: grunting / movement",
            "08:57-11:42: unsettled",
            "13:12-13:36: unsettled",
            "13:55-15:42: movement",
            "19:36-20:25: yawn / movement",
            "24:19-24:29: movement",
        ],
        "continuous_notes": [],
    },
    "5.2": {
        "co_bedding": False,
        "position": "supine",
        "lid": "closed",
        "interventions": [],
        "transients": [
            "00:16-03:54: crying",
            "04:06-04:35: crying",
            "09:26-11:46: movement/crying",
            "15:07-16:26: movement",
            "23:53-24:15: movement",
        ],
        "continuous_notes": [],
    },
    "5.3": {
        "co_bedding": False,
        "position": "prone",
        "lid": "closed",
        "interventions": [],
        "transients": [
            "02:20-04:45: unsettled / grunting",
            "06:58-07:30: grunting / movement",
            "10:20-12:13: unsettled / grunting",
            "14:17-14:50: grunting",
            "15:59-16:20: unsettled / movement",
            "18:33-19:12: grunting/movement",
            "23:35-24:06: grunting/movement",
        ],
        "continuous_notes": [],
    },
    "6.1": {
        "co_bedding": False,
        "position": "supine",
        "lid": "closed",
        "interventions": [
            "12:43-13:22: nurse moves bed",
            "16:58-17:23: nurse at the bed",
        ],
        "transients": [
            "02:56-04:28: movement/grunting",
            "05:05-05:20: movement",
            "06:31-07:40: grunting / yawn",
            "08:17-10:00: movement",
            "12:25-15:55: movement",
            "18:12-18:58: grunting/movement",
            "21:09-22:25: movement",
            "23:30-24:33: grunting",
            "24:23-25:00 crying",
        ],
        "continuous_notes": [],
    },
    "6.2": {
        "co_bedding": False,
        "position": "prone",
        "lid": "closed",
        "interventions": [],
        "transients": [
            "05:52-06:35: unsettled",
            "11:13-12:10: grunting / movement",
            "14:10-14:50: grunting / movement",
            "16:42-17:14: grunting",
            "18:59-19:43: unsettled",
            "22:50-23:28: unsettled",
        ],
        "continuous_notes": [],
    },
    "6.3": {
        "co_bedding": False,
        "position": "supine",
        "lid": "closed",
        "interventions": [],
        "transients": [
            "04:22-05:36: grunting / movement",
            "08:39-08:57: yawn",
            "09:04-09:43: grunting / movement hands",
            "10:32-11:30: movement",
            "11:45-12:16: unsettled",
            "14:11-16:03: grunting / movement",
            "18:11-19:21: movement",
            "21:07-22:23: movement",
        ],
        "continuous_notes": [],
    },
    "7.1": {
        "co_bedding": False,
        "position": "supine",
        "lid": "closed",
        "interventions": [],
        "transients": [
            "05:10-05:35: unsettled",
            "11:06-12:45: movement",
            "17:04-17:34: unsettled",
        ],
        "continuous_notes": [],
    },
    "7.2": {
        "co_bedding": True,
        "position": "supine",
        "lid": "closed",
        "interventions": [],
        "transients": [
            "02:07-02:29: unsettled",
            "02:44-03:54: sibling unsettled",
            "08:19-10:01: yawn / movement",
            "11:22-11:47: sibling unsettled",
            "14:18-14:45: sibling unsettled",
            "15:09-15:17: movement",
            "16:27-16:42: unsettled",
            "18:55-19:08: sibling unsettled",
            "19:50-20:18: unsettled",
        ],
        "continuous_notes": [],
    },
    "7.3": {
        "co_bedding": True,
        "position": "prone",
        "lid": "closed",
        "interventions": [
            "02:50-03:15: fasten O2-Sensor",
        ],
        "transients": [
            "01:38-02:14: unsettled",
        ],
        "continuous_notes": [],
    },
    "8.1": {
        "co_bedding": False,
        "position": "supine",
        "lid": "closed",
        "interventions": [],
        "transients": [
            "05:41-06:39: movement",
            "08:19-09:01: yawn / movement",
            "13:02-13:17: yawn / movement",
            "16:00-16:48: yawn / movement",
            "17:38-18:00: movement",
            "19:21-20:21: yawn / movement",
            "22:18-22:35: yawn / movement",
        ],
        "continuous_notes": ["all time hands movement"],
    },
    "8.2": {
        "co_bedding": True,
        "position": "supine",
        "lid": "closed",
        "interventions": [],
        "transients": [
            "02:53-03:33: grunting / movement",
            "05:14-06:04: grunting / movement",
            "12:18-13:08: grunting / movement",
            "16:15-17:02: movement",
            "19:15-20:17: unsettled / movement",
        ],
        "continuous_notes": [],
    },
    "8.3": {
        "co_bedding": True,
        "position": "prone",
        "lid": "closed",
        "interventions": [
            "06:00-06:41: nurse at sibling",
        ],
        "transients": [
            "02:34-02:53: grunting / movement",
            "06:20-06:47: unsettled",
            "10:34-11:08: grunting",
        ],
        "continuous_notes": [],
    },
    "9.1": {
        "co_bedding": False,
        "position": "supine",
        "lid": "closed",
        "interventions": [],
        "transients": [
            "11:12-11:28: yawn",
            "12:56-13:11: grunting",
            "15:13-15:42: unsettled / movement",
            "19:32-19:56: grunting",
            "20:00-20:12: movement",
        ],
        "continuous_notes": [],
    },
    "9.2": {
        "co_bedding": False,
        "position": "supine",
        "lid": "closed",
        "interventions": [],
        "transients": [
            "01:05-02:38: movement / grunting",
            "04:11-04:18: grunting",
            "04:58-06:49: movement",
            "11:00-11:11: movement",
            "12:04-12:51: movement",
            "15:07-15:37: movement",
            "19:49-20:51: movement",
            "22:13-22:27: grunting",
            "23:40-25:00: movement / grunting",
        ],
        "continuous_notes": [],
    },
    "9.3": {
        "co_bedding": False,
        "position": "supine",
        "lid": "closed",
        "interventions": [],
        "transients": [
            "01:00-01:59: grunting / movement",
            "03:49-03:57: grunting / movement",
            "08:55-09:38: grunting / movement",
            "10:27-10:59: grunting / movement",
            "15:01-16:03: grunting / movement",
            "17:45-18:02: grunting / movement",
            "18:52-19:11: grunting / movement",
            "23:23-24:19: grunting / movement",
        ],
        "continuous_notes": [],
    },
    "10.1": {
        "co_bedding": False,
        "position": "supine",
        "lid": "closed",
        "interventions": [],
        "transients": [
            "01:13-01:37: movement",
            "03:24-04:25: yawn / grunting / movement",
            "06:43-07:37: movement / grunting",
            "10:58-11:28: grunting / movement",
            "15:18-16:27: yawn / movement",
            "18:30-19:27: movement",
        ],
        "continuous_notes": [],
    },
    "10.2": {
        "co_bedding": False,
        "position": "prone",
        "lid": "closed",
        "interventions": [],
        "transients": [
            "05:49-06:37: grunting / movement",
            "09:10-09:23: movement",
            "11:07-11:46: movement",
            "12:45-13:09: movement / grunting",
            "14:33-15:13: grunting",
            "20:04-20:10: yawn / movement",
            "22:58-23:04: yawn",
        ],
        "continuous_notes": [],
    },
    "10.3": {
        "co_bedding": False,
        "position": "prone",
        "lid": "closed",
        "interventions": [],
        "transients": [
            "04:01-05:13: movement",
            "09:28-09:45: movement / grunting",
            "13:18-13:56: grunting / movement",
            "17:17-18:14: grunting / movement",
            "21:07-22:14: grunting / movement",
        ],
        "continuous_notes": [],
    },
    "11.1": {
        "co_bedding": False,
        "position": "supine",
        "lid": "closed",
        "interventions": [],
        "transients": [
            "02:04-03:21: grunting / movement",
            "05:16-05:33: yawn / movement",
            "09:29-10:05: yawn / movement",
            "12:47-14:20: grunting / yawn / movement",
            "18:31-18:46: grunting / movement",
            "18:47-19:29: grunting",
            "20:59-21:33: movement",
            "23:52-24:23: grunting / movement",
        ],
        "continuous_notes": [],
    },
    "11.2": {
        "co_bedding": False,
        "position": "supine",
        "lid": "closed",
        "interventions": [],
        "transients": [
            "02:24-03:46: yawn / movement",
            "06:28-06:37: grunting",
            "07:11-07:56: movement",
            "09:13-09:41: movement",
            "11:27-11:52: grunting / movement",
            "15:24-16:58: movement / grunting",
            "21:39-22:31: movement / grunting",
        ],
        "continuous_notes": [],
    },
    "11.3": {
        "co_bedding": False,
        "position": "supine",
        "lid": "closed",
        "interventions": [
            "09:48-10:35: nurse walks along the bed",
        ],
        "transients": [
            "02:30-02:52: movement",
            "05:55-06:12: grunting / movement",
            "20:47-21:05: grunting / movement",
            "23:15-24:31: movement",
        ],
        "continuous_notes": [],
    },
    "12.1": {
        "co_bedding": False,
        "position": "prone",
        "lid": "closed",
        "interventions": [
            "05:00: nurse walks along the bed",
            "06:22: nurse walks along the bed",
        ],
        "transients": [
            "02:36-03:29: movement / yawn",
            "09:02-09:51: movement / grunting",
            "09:58-19:44: hiccups",
            "11:21-12:10: movement",
            "15:50-16:45: yawn / movement",
            "17:24-17:37: movement",
            "18:35-19:29: movement",
            "20:15-20:43: movement",
            "22:00-22:26: yawn / movement",
        ],
        "continuous_notes": [],
    },
    "12.2": {
        "co_bedding": False,
        "position": "prone",
        "lid": "closed",
        "interventions": [],
        "transients": [
            "01:38-02:26: grunting",
            "07:32-08:02: grunting / movement",
            "09:34-09:40: movement",
            "10:37-11:05: yawn / movement",
            "15:33-16:01: grunting",
            "17:03-17:16: grunting",
            "18:43-18:53: yawn",
            "20:30-20:42: grunting",
            "23:36-25:00: hiccups",
        ],
        "continuous_notes": [],
    },
    "12.3": {
        "co_bedding": False,
        "position": "supine",
        "lid": "closed",
        "interventions": [
            "01:12-01:17: mother walks along the bed",
            "10:47-11:16: nurse at bed",
        ],
        "transients": [
            "01:21-02:31: movement",
            "04:55-05:02: yawn / movement",
            "07:46-09:02: movement / yawn",
            "09:15-09:24: movement",
            "10:40-11:18: movement",
            "13:08-13:37: movement",
            "15:33-16:04: movement",
            "16:11-16:53: yawn / movement",
            "16:58-17:24: crying",
            "19:07-20:01: movement",
        ],
        "continuous_notes": [],
    },
}

_RANGE_RE = re.compile(r"^\s*(\d{2}):(\d{2})\s*-\s*(\d{2}):(\d{2})\s*:?\s*(.+?)\s*$")
_POINT_RE = re.compile(r"^\s*(\d{2}):(\d{2})\s*:\s*(.+?)\s*$")


@dataclass(frozen=True)
class ClinicalEvent:
    measurement: str
    start_s: float
    end_s: float
    is_point: bool
    column: str  # "interventions" | "transients"
    raw_text: str
    label: str
    category: str  # "infant_movement" | "vocal_transient" | "care_intervention" | "twin_interference"
    direct_bedside: bool
    ambient_room: bool
    tags: tuple[str, ...]


def _mmss_to_sec(mm: str, ss: str) -> float:
    sec = 60 * int(mm) + int(ss)
    if sec < 0 or sec > 1500:
        raise ValueError(f"Timestamp out of [0, 1500] s bounds: {mm}:{ss}")
    return float(sec)


def categorize_event(label: str, column: str) -> tuple[str, bool, bool, tuple[str, ...]]:
    """Deterministically categorize a verbatim annotation entry."""
    low = label.lower().strip()
    tags: list[str] = []

    is_sibling = "sibling" in low
    is_ambient = "present in" in low
    has_movement = any(k in low for k in ("movement", "unsettled", "twitch", "pulls cables"))
    has_vocal = any(k in low for k in ("grunting", "crying", "yawn", "hiccups"))

    if is_sibling:
        tags.append("twin_interference")
    if column == "interventions" and not is_sibling:
        tags.append("care_intervention")
        if is_ambient:
            tags.append("ambient_room_presence")
        else:
            tags.append("direct_bedside_intervention")
    if has_movement and not is_sibling:
        tags.append("infant_movement")
    if has_vocal and not is_sibling:
        tags.append("vocal_transient")

    if is_sibling:
        primary = "twin_interference"
    elif column == "interventions":
        primary = "care_intervention"
    elif has_movement:
        primary = "infant_movement"
    elif has_vocal:
        primary = "vocal_transient"
    else:
        raise ValueError(f"Unrecognized annotation label={label!r} in column={column!r}")

    direct_bedside = (primary == "care_intervention") and (not is_ambient)
    return primary, direct_bedside, is_ambient, tuple(tags)


def parse_session_events(
    measurement: str,
    point_half_width_s: float = 5.0,
) -> list[ClinicalEvent]:
    """Parse all intervention and transient intervals for session ``measurement``."""
    if measurement not in CLINICAL_PROTOCOLS:
        raise KeyError(f"Unknown session {measurement!r}")
    rec = CLINICAL_PROTOCOLS[measurement]
    events: list[ClinicalEvent] = []
    hw = float(point_half_width_s)
    for col in ("interventions", "transients"):
        for raw in rec[col]:
            m_rng = _RANGE_RE.match(raw)
            if m_rng is not None:
                s0 = _mmss_to_sec(m_rng.group(1), m_rng.group(2))
                s1 = _mmss_to_sec(m_rng.group(3), m_rng.group(4))
                if s1 <= s0:
                    raise ValueError(f"Non-positive interval in {measurement}: {raw!r}")
                lbl = m_rng.group(5).strip()
                is_pt = False
            else:
                m_pt = _POINT_RE.match(raw)
                if m_pt is None:
                    raise ValueError(f"Could not parse annotation entry in {measurement}: {raw!r}")
                tc = _mmss_to_sec(m_pt.group(1), m_pt.group(2))
                s0 = max(0.0, tc - hw)
                s1 = min(1500.0, tc + hw)
                lbl = m_pt.group(3).strip()
                is_pt = True
            cat, direct, ambient, tags = categorize_event(lbl, col)
            events.append(
                ClinicalEvent(
                    measurement=measurement,
                    start_s=float(s0),
                    end_s=float(s1),
                    is_point=is_pt,
                    column=col,
                    raw_text=raw,
                    label=lbl,
                    category=cat,
                    direct_bedside=direct,
                    ambient_room=ambient,
                    tags=tags,
                )
            )
    return events


def _interval_union_overlap_fraction(
    t_starts: np.ndarray,
    t_ends: np.ndarray,
    intervals: list[tuple[float, float]],
) -> np.ndarray:
    """Exact fractional overlap of each `[t_start, t_end]` window with a union of intervals."""
    out = np.zeros(t_starts.shape[0], dtype=np.float64)
    if not intervals:
        return out
    sorted_iv = sorted(intervals, key=lambda x: (x[0], x[1]))
    merged: list[tuple[float, float]] = [sorted_iv[0]]
    for a, b in sorted_iv[1:]:
        la, lb = merged[-1]
        if a <= lb:
            merged[-1] = (la, max(lb, b))
        else:
            merged.append((a, b))
    dur = np.maximum(t_ends - t_starts, 1e-12)
    for a, b in merged:
        ov = np.maximum(0.0, np.minimum(t_ends, b) - np.maximum(t_starts, a))
        out += ov / dur
    return np.clip(out, 0.0, 1.0)


def label_session_windows(
    measurement: str,
    t_centers_s: np.ndarray | int,
    win_len_s: float = 30.0,
    hop_s: float = 2.0,
    point_half_width_s: float = 5.0,
) -> dict[str, Any]:
    """Compute exact per-window fractional overlaps and strata masks for a session."""
    if isinstance(t_centers_s, (int, np.integer)):
        tc = 0.5 * float(win_len_s) + float(hop_s) * np.arange(int(t_centers_s), dtype=np.float64)
    else:
        tc = np.asarray(t_centers_s, dtype=np.float64).ravel()
    half_w = 0.5 * float(win_len_s)
    t_starts = tc - half_w
    t_ends = tc + half_w

    events = parse_session_events(measurement, point_half_width_s=point_half_width_s)
    iv_inf = [(e.start_s, e.end_s) for e in events if "infant_movement" in e.tags]
    iv_voc = [(e.start_s, e.end_s) for e in events if "vocal_transient" in e.tags]
    iv_voc_pure = [(e.start_s, e.end_s) for e in events if e.category == "vocal_transient"]
    iv_care = [(e.start_s, e.end_s) for e in events if "care_intervention" in e.tags]
    iv_bed = [(e.start_s, e.end_s) for e in events if e.direct_bedside]
    iv_twin = [(e.start_s, e.end_s) for e in events if "twin_interference" in e.tags]
    iv_any = [(e.start_s, e.end_s) for e in events]
    iv_rbm_active = iv_inf + iv_bed + iv_twin

    ov_inf = _interval_union_overlap_fraction(t_starts, t_ends, iv_inf)
    ov_voc = _interval_union_overlap_fraction(t_starts, t_ends, iv_voc)
    ov_voc_pure = _interval_union_overlap_fraction(t_starts, t_ends, iv_voc_pure)
    ov_care = _interval_union_overlap_fraction(t_starts, t_ends, iv_care)
    ov_bed = _interval_union_overlap_fraction(t_starts, t_ends, iv_bed)
    ov_twin = _interval_union_overlap_fraction(t_starts, t_ends, iv_twin)
    ov_any = _interval_union_overlap_fraction(t_starts, t_ends, iv_any)
    ov_active = _interval_union_overlap_fraction(t_starts, t_ends, iv_rbm_active)

    return {
        "measurement": measurement,
        "t_centers_s": tc,
        "overlap_infant_movement": ov_inf,
        "overlap_vocal_transient": ov_voc,
        "overlap_pure_vocal_transient": ov_voc_pure,
        "overlap_care_intervention": ov_care,
        "overlap_direct_bedside": ov_bed,
        "overlap_twin_interference": ov_twin,
        "overlap_any_event": ov_any,
        "overlap_active_rbm": ov_active,
        "is_clinical_quiet": (ov_any <= 0.0),
        "is_infant_movement": (ov_inf > 0.0),
        "is_vocal_transient": (ov_voc > 0.0),
        "is_pure_vocal_transient": (ov_voc_pure > 0.0),
        "is_care_intervention": (ov_care > 0.0),
        "is_direct_bedside": (ov_bed > 0.0),
        "is_twin_interference": (ov_twin > 0.0),
        "is_any_annotated_event": (ov_any > 0.0),
        "is_active_rbm": (ov_active > 0.0),
        "is_active_rbm_gt20pct": (ov_active >= 0.20),
        "has_continuous_hands_movement": bool(CLINICAL_PROTOCOLS[measurement]["continuous_notes"]),
    }


def extract_annotated_episodes(
    measurement: str,
    include_categories: tuple[str, ...] = ("infant_movement", "care_intervention", "twin_interference"),
    exclude_ambient_room: bool = True,
    min_gap_s: float = 10.0,
    point_half_width_s: float = 5.0,
) -> list[dict[str, Any]]:
    """Merge overlapping/adjacent clinical annotation intervals into discrete episodes."""
    events = parse_session_events(measurement, point_half_width_s=point_half_width_s)
    selected = [
        e
        for e in events
        if e.category in include_categories and not (exclude_ambient_room and e.ambient_room)
    ]
    if not selected:
        return []
    selected.sort(key=lambda e: (e.start_s, e.end_s))
    merged: list[dict[str, Any]] = []
    for e in selected:
        if not merged or e.start_s > merged[-1]["end_s"] + float(min_gap_s):
            merged.append(
                {
                    "measurement": measurement,
                    "start_s": float(e.start_s),
                    "end_s": float(e.end_s),
                    "categories": [e.category],
                    "direct_bedside": bool(e.direct_bedside),
                    "labels": [e.raw_text],
                }
            )
        else:
            cur = merged[-1]
            cur["end_s"] = max(float(cur["end_s"]), float(e.end_s))
            if e.category not in cur["categories"]:
                cur["categories"].append(e.category)
            cur["direct_bedside"] = bool(cur["direct_bedside"] or e.direct_bedside)
            cur["labels"].append(e.raw_text)
    return merged


def verify_against_locked_protocols() -> dict[str, Any]:
    """Assert 100% session-level parity with locked ``paper_workspace/src/protocols.py``."""
    from paper_workspace.src.protocols import MEASURE_INFO

    mismatches: list[str] = []
    if set(CLINICAL_PROTOCOLS.keys()) != set(MEASURE_INFO.keys()):
        raise AssertionError("Session key mismatch between clinical_annotations and protocols.py")
    total_events = 0
    total_interventions = 0
    total_transients = 0
    for m, (pos, cobed, lid) in MEASURE_INFO.items():
        rec = CLINICAL_PROTOCOLS[m]
        if (rec["position"], bool(rec["co_bedding"]), rec["lid"]) != (pos, bool(cobed), lid):
            mismatches.append(m)
        evs = parse_session_events(m)
        total_events += len(evs)
        total_interventions += len(rec["interventions"])
        total_transients += len(rec["transients"])
    if mismatches:
        raise AssertionError(f"Protocol metadata mismatch on sessions: {mismatches}")
    return {
        "n_sessions": len(CLINICAL_PROTOCOLS),
        "n_patients": len(PATIENT_DEMOGRAPHICS),
        "total_events": int(total_events),
        "total_interventions": int(total_interventions),
        "total_transients": int(total_transients),
        "protocol_parity": True,
    }


def summarize_cohort_annotations() -> dict[str, Any]:
    """Return cohort-wide annotation summary statistics across all 36 sessions."""
    summary = verify_against_locked_protocols()
    by_cat: dict[str, int] = {
        "infant_movement": 0,
        "vocal_transient": 0,
        "care_intervention": 0,
        "twin_interference": 0,
    }
    n_direct_bedside = 0
    n_ambient = 0
    n_point = 0
    for m in sorted(CLINICAL_PROTOCOLS.keys()):
        for e in parse_session_events(m):
            by_cat[e.category] += 1
            if e.direct_bedside:
                n_direct_bedside += 1
            if e.ambient_room:
                n_ambient += 1
            if e.is_point:
                n_point += 1
    summary.update(
        {
            "counts_by_primary_category": by_cat,
            "n_direct_bedside_interventions": int(n_direct_bedside),
            "n_ambient_room_interventions": int(n_ambient),
            "n_point_timestamps": int(n_point),
        }
    )
    return summary
