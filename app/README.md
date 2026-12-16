---
title: Namib Lichen Explorer
emoji: 🛰️
colorFrom: yellow
colorTo: green
sdk: gradio
sdk_version: 6.33.0
app_file: app.py
pinned: false
short_description: Paper → study site → lichen, suitability and was-here maps
---

# Namib Lichen Explorer

Find a study site in a scientific paper, then map lichen fields, habitat suitability and "was-here"
candidates around it from Sentinel-2 imagery (Microsoft Planetary Computer).

EECS E6893 Big Data Analytics final project (Columbia University, Fall 2026), Emilia Topp-Johnson.
Pilot for Fulbright fieldwork at the Gobabeb – Namib Research Institute (2027).

- **Tab 1, From a paper:** an LLM (GPT-4o mini) extracts study sites with a verbatim quote; coordinates are
  converted in code and only sites inside Namibia are offered for mapping.
- **Tab 2, Map an area:** a point inside Namibia, a square size and a scene count. Hover over the maps to read
  latitude, longitude and model values.

Models were trained on hand-drawn labels near Gobabeb; was-here cells are places to check, not proof of loss.
