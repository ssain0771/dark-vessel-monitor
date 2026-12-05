---
id: K2
title: Non-vessel radar returns and SAR detection limits
tags: dark
source: Paolo et al. 2022, "xView3-SAR: Detecting Dark Fishing Activity Using Synthetic Aperture Radar Imagery", NeurIPS Datasets and Benchmarks
---
- Fixed structures (platforms, wind turbines, navigation buoys, aquaculture gear) can give
  vessel-like returns in Sentinel-1 imagery.
- [when: near_land] Rocks, small islets and shoreline features can give vessel-like returns
  close to the coast.
- [when: sea_ice] Sea ice and icebergs give strong, vessel-like returns.
- [when: ambiguity_source] Azimuth ambiguities are faint copies of a much brighter target (a large
  vessel, or a bright structure on shore),
  displaced along the satellite track.
- [when: weak_return] A return only slightly above the surrounding sea clutter can be clutter
  or speckle rather than an object.
- Small, non-metallic hulls are often missed; vessels below roughly 15-20 m are often not
  detected at Sentinel-1's 10 m pixel spacing.
- A detector score expresses how vessel-like a return looks, not what the object is.
