[← Collection](../README.md#collection) · [Full index](catalog.csv) · [Reading the tables](../README.md#reading-the-tables)

# Oceans, ice and hydrology

[Global ocean](#global-ocean-forecasts) · [Marine hazards](#marine-heatwaves-and-waves) · [Ice](#sea-ice-and-glaciers) · [Hydrology](#streamflow-and-floods) · [Land surface](#land-surface-and-ecosystems)

## Global ocean forecasts

These models predict ocean circulation and upper-ocean conditions. Compare them with [OceanBench](datasets.md#weather-and-ocean-forecasts) and the [sea surface temperature studies](forecasting.md#ocean-and-temperature-prediction).

| Paper | Venue | Year | Resources |
|:---|:---|---:|:---|
| [ExtremeOceanBench: Benchmarking Global Ocean Forecasting Models Under Extreme Events](https://arxiv.org/abs/2612.26048) | AAAI (AISI, accepted) | 2027 | [Code](https://github.com/ziyuejiang80/ExtremeOceanBench) · [Data](https://github.com/ziyuejiang80/ExtremeOceanBench/tree/main/dataset) |
| [FuXi-Ocean · A deep learning global ocean forecasting model with sub-daily and eddy-resolving resolution](https://www.nature.com/articles/s41612-026-01444-2) | npj Climate and Atmospheric Science | 2026 | [Inference](https://github.com/huangqiusheng/FuXi-Ocean) · [NeurIPS 2025](https://proceedings.neurips.cc/paper_files/paper/2025/hash/2eea2b3ce7266e83785692cebbe1381d-Abstract-Conference.html) |
| [Data-driven global ocean model resolving atmospherically forced ocean dynamics](https://doi.org/10.1126/sciadv.aed1225) | Science Advances | 2026 | [Code](https://github.com/jeonghwan723/KIST-Ocean) · [Input statistics](https://github.com/jeonghwan723/KIST-Ocean/tree/main/data) |
| [Deep Learning-Based Statistical Downscaling of Sea Surface Temperature Using a Residual Corrective Neural Network](https://doi.org/10.1029/2025JH000967) | JGR: Machine Learning and Computation | 2026 | [Code](https://github.com/OnkaraJadhav/RCNN_Statistical_Downscaling) · [arXiv](https://arxiv.org/abs/2608.10022) |
| [Neptune: An AI model for Global Ocean Subseasonal Prediction](https://arxiv.org/abs/2609.08606) | arXiv | 2026 | [PDF](https://arxiv.org/pdf/2609.08606) |
| [OceanLight: Efficient Global Ocean Forecasting via Geometry-Adaptive Unstructured Mesh Representation](https://arxiv.org/abs/2608.16070) | arXiv | 2026 | [Code](https://github.com/Rowena-929/OceanLight) |
| [DLESyM-Ocean: A Deep Learning Probabilistic Global Model for Simulating Present-Day Upper Ocean and Sea Ice](https://arxiv.org/abs/2608.11545) | arXiv | 2026 | [PDF](https://arxiv.org/pdf/2608.11545) |
| [AxiomOcean: Forecasting the Three-Dimensional Structure of the Upper Ocean](https://arxiv.org/abs/2605.10455) | arXiv | 2026 | [PDF](https://arxiv.org/pdf/2605.10455) |
| [Representing the Surface Ocean in ECMWF's data-driven forecasting system AIFS](https://arxiv.org/abs/2604.25559) | arXiv | 2026 | [PDF](https://arxiv.org/pdf/2604.25559) |
| [Data-driven ensemble prediction of the global ocean](https://arxiv.org/abs/2603.19591) | arXiv | 2026 | [PDF](https://arxiv.org/pdf/2603.19591) |
| [Eddy-Resolving Global Ocean Forecasting with Multi-Scale Graph Neural Networks](https://arxiv.org/abs/2601.12775) | arXiv | 2026 | [PDF](https://arxiv.org/pdf/2601.12775) |
| [GLONET: Mercator's End-to-End Neural Global Ocean Forecasting System](https://agupubs.onlinelibrary.wiley.com/doi/10.1029/2025JH000686) | JGR: Machine Learning and Computation | 2025 | [Inference](https://huggingface.co/mercator-ocean/GLONET/tree/main/inference) · [Weights](https://huggingface.co/mercator-ocean/GLONET/tree/main/weights_and_stats) |
| [WenHai · Forecasting the eddying ocean with a deep neural network](https://www.nature.com/articles/s41467-025-57389-2) | Nature Communications | 2025 | [Inference](https://github.com/Cuiyingzhe/WenHai) · [Data](https://github.com/Cuiyingzhe/WenHai/tree/main/ncomm_sourcedata) · [Weights](https://drive.google.com/drive/folders/1YqxIg23Glmb80A4FVG2Ee6_8T2cLXBTH) |
| [XiHe: A Data-Driven Model for Global Ocean Eddy-Resolving Forecasting](https://arxiv.org/abs/2402.02995) | arXiv | 2024 | [Inference](https://github.com/Ocean-Intelligent-Forecasting/XiHe-GlobalOceanForecasting) · [Data + weights](https://pan.baidu.com/s/1cU6HL5_fK3spra6GtTFV5w?pwd=u52l) |

## Marine heatwaves and waves

Marine heatwaves involve persistent temperature anomalies. Wind and wave forecasts address a different set of hazards at sea.

| Paper | Venue | Year | Resources |
|:---|:---|---:|:---|
| [Global Subseasonal-to-Seasonal Marine Heatwave Forecasts Boosted by Explainable Deep Learning](https://agupubs.onlinelibrary.wiley.com/doi/10.1029/2026JH001380) | JGR: Machine Learning and Computation | 2026 | [Code](https://doi.org/10.5281/zenodo.21149351) |
| [A lightweight physics-aware framework for multi-scale marine heatwaves forecasting](https://www.nature.com/articles/s41612-026-01367-y) | npj Climate and Atmospheric Science | 2026 | [Code](https://github.com/Mindywu012/MARINA) |
| [Observation-Driven Correction of Numerical Weather Prediction for Marine Winds](https://agupubs.onlinelibrary.wiley.com/doi/10.1029/2025JH001174) | JGR: Machine Learning and Computation | 2026 | [Code](https://github.com/Earth-Intelligence-Lab/marine-wind-forecasting) · [Data](https://doi.org/10.5281/zenodo.17793234) · [arXiv](https://arxiv.org/abs/2512.03606) |
| [BridgeCast: Bridging Ocean Wave Forecasts to Reanalysis via Flow Matching with Exogenous Variables](https://arxiv.org/abs/2610.03759) | arXiv | 2026 | [PDF](https://arxiv.org/pdf/2610.03759) |
| [Ocean Wave Forecasting With Deep Learning as Alternative to Conventional Models](https://agupubs.onlinelibrary.wiley.com/doi/10.1029/2025MS005285) | JAMES | 2025 | [Code + data + weights](https://doi.org/10.5281/zenodo.15620954) |
| [Seasonal forecasting of subsurface marine heatwaves](https://www.nature.com/articles/s43247-023-00892-5) | Communications Earth & Environment | 2023 | [Data](https://doi.org/10.5281/zenodo.7973986) |

## Sea ice and glaciers

Sea ice concentration, glacier mass balance and surface meltwater measure different aspects of the cryosphere. Use the target variable to choose a baseline.

| Paper | Venue | Year | Resources |
|:---|:---|---:|:---|
| [Advancing global sea ice prediction capabilities using a fully coupled climate model with integrated machine learning](https://doi.org/10.1126/sciadv.ady8957) | Science Advances | 2026 | [Code](https://github.com/William-gregory/SIS2/releases/tag/1.0) · [Data + weights](https://doi.org/10.5281/zenodo.17654482) |
| [Physics-constrained generative machine learning-based high-resolution downscaling of Greenland's surface mass balance and surface temperature](https://doi.org/10.5194/tc-20-1841-2026) | The Cryosphere | 2026 | [Code](https://github.com/NilsBochow/greenland_downscaling) · [Data](https://doi.org/10.5281/zenodo.18241574) |
| [Graph neural networks for Antarctic sea ice concentration forecasting](https://www.nature.com/articles/s41598-026-70984-7) | Scientific Reports | 2026 | [PDF](https://www.nature.com/articles/s41598-026-70984-7_reference.pdf) |
| [PIKA: A Physics-Informed Koopman Autoencoder for Glacier Mass Balance Forecasting](https://arxiv.org/abs/2612.13758) | arXiv | 2026 | [Code](https://github.com/anonymous-research-submission-1/PIKA) · [Data](https://github.com/anonymous-research-submission-1/PIKA/tree/main/data) |
| [Arctic E2E: An End-to-End Framework for Forecasting Arctic Sea Ice and Upper-Ocean States from Heterogeneous Observations](https://arxiv.org/abs/2611.35016) | arXiv | 2026 | [PDF](https://arxiv.org/pdf/2611.35016) |
| [Seasonality-Aware Hybrid Convolutional Transformer for Antarctic Sea Ice Concentration Forecasting](https://arxiv.org/abs/2608.30654) | arXiv | 2026 | [PDF](https://arxiv.org/pdf/2608.30654) |
| [Scalable, Likelihood-Free Calibration of Ice-Sheet Models with Deep Diffusion Emulators and Feature Matching](https://arxiv.org/abs/2608.29642) | arXiv | 2026 | [Code](https://github.com/khwi97/E-and-C-PSU-3D-DFM2) · [Data](https://github.com/khwi97/E-and-C-PSU-3D-DFM2/tree/main/newdata) |
| [SIFusion: A Unified Fusion Framework for Multi-granularity Arctic Sea Ice Forecasting](https://proceedings.neurips.cc/paper_files/paper/2025/hash/ca43ec7dfe665578015dff613b01a837-Abstract-Conference.html) | NeurIPS | 2025 | [PDF](https://proceedings.neurips.cc/paper_files/paper/2025/file/ca43ec7dfe665578015dff613b01a837-Paper-Conference.pdf) |
| [Investigating the Impact of Feature Reduction for Deep Learning-based Seasonal Sea Ice Forecasting](https://proceedings.mlr.press/v265/uebbing25a.html) | NLDL | 2025 | [PDF](https://raw.githubusercontent.com/mlresearch/v265/main/assets/uebbing25a/uebbing25a.pdf) · [OpenReview](https://openreview.net/forum?id=7TwvcPAyxX) |
| [MeltwaterBench: Deep learning for spatiotemporal downscaling of surface meltwater](https://arxiv.org/abs/2512.12142) | arXiv | 2025 | [Code](https://github.com/blutjens/meltwaterbench) · [Data](https://huggingface.co/datasets/blutjens/meltwaterbench) |
| [Generative AI models capture realistic sea-ice evolution from days to decades](https://arxiv.org/abs/2508.14984) | arXiv | 2025 | [Code](https://github.com/cerea-daml/gensim) · [Sample data](https://doi.org/10.5281/zenodo.17535317) · [Weights](https://huggingface.co/tobifinn/GenSIM) |
| [IceNet · Seasonal Arctic sea ice forecasting with probabilistic deep learning](https://www.nature.com/articles/s41467-021-25257-4) | Nature Communications | 2021 | [Code](https://github.com/tom-andersson/icenet-paper) · [Data + weights](https://doi.org/10.5285/71820e7d-c628-4e32-969f-464b7efb187c) |

## Streamflow and floods

A key distinction in these studies is whether the model has seen discharge observations from the test basin during training.

| Paper | Venue | Year | Resources |
|:---|:---|---:|:---|
| [HydroDiffusion: Diffusion-Based Probabilistic Streamflow Forecasting With a State Space Backbone](https://doi.org/10.1029/2025WR043158) | Water Resources Research | 2026 | [Code](https://github.com/yhwang08/HydroDiffusion) · [Data + weights](https://huggingface.co/yhwang08/HydroDiffusion/tree/main) |
| [Toward a Hydrological Foundation Model Through Contrastive Land-Atmosphere Pretraining](https://agupubs.onlinelibrary.wiley.com/doi/10.1029/2026WR043598) | Water Resources Research | 2026 | [Code](https://doi.org/10.5281/zenodo.18050721) |
| [Geospatial Foundation Embeddings as Transferable Catchment Descriptors](https://agupubs.onlinelibrary.wiley.com/doi/10.1029/2026GL122814) | Geophysical Research Letters | 2026 | [Code + data](https://doi.org/10.5281/zenodo.19157884) |
| [Foundation-Scale Satellite Embeddings Reframe Hydrological Generalization as a Representation Problem](https://agupubs.onlinelibrary.wiley.com/doi/10.1029/2025GL121604) | Geophysical Research Letters | 2026 | [Code + weights](https://doi.org/10.5281/zenodo.19234398) |
| [AIFL: A Global Daily Streamflow Forecasting Model Using a Deterministic LSTM Pre-trained on ERA5-Land and Fine-tuned on IFS](https://doi.org/10.1016/j.jhydrol.2026.136064) | Journal of Hydrology | 2026 | [arXiv](https://arxiv.org/abs/2602.16579) |
| [Assessing global flood risk from atmospheric rivers through physically guided machine learning](https://www.nature.com/articles/s41598-026-67280-9) | Scientific Reports | 2026 | [Google Research](https://research.google/pubs/assessing-global-flood-risk-from-atmospheric-rivers-through-physically-guided-machine-learning/) |
| [Context-Aware Concept Distillation for Trustworthy Flood Prediction](https://ijcai.org/proceedings/2026/810) | IJCAI | 2026 | [Code](https://github.com/eli-levinkopf/cacd-flood) · [Data + weights](https://github.com/eli-levinkopf/cacd-flood/releases/tag/v1.0-ijcai26) |
| [Data-efficient flood depth prediction through domain-aware coreset selection and tabular foundation models](https://doi.org/10.1016/j.cacaie.2026.100268) | Computer-Aided Civil and Infrastructure Engineering | 2026 | [arXiv](https://arxiv.org/abs/2606.05265) |
| [HydroFM: Toward a Hydrological Foundation Model through Process-Informed Adaptation](https://arxiv.org/abs/2612.00328) | arXiv | 2026 | [PDF](https://arxiv.org/pdf/2612.00328) |
| [Distributed Hydrological Modeling in the Feature Space](https://arxiv.org/abs/2609.32971) | arXiv | 2026 | [PDF](https://arxiv.org/pdf/2609.32971) |
| [Probabilistic Diffusion Models Advance Extreme Flood Forecasting](https://doi.org/10.1029/2025GL115705) | Geophysical Research Letters | 2025 | [Code](https://github.com/ozg2021/DRUM) · [Sample data](https://github.com/ozg2021/DRUM/tree/main/data_example) · [Weights](https://github.com/ozg2021/DRUM/tree/main/final_models) |
| [Global prediction of extreme floods in ungauged watersheds](https://www.nature.com/articles/s41586-024-07145-1) | Nature | 2024 | [Code](https://github.com/google-research-datasets/global_streamflow_model_paper) · [Data](https://doi.org/10.5281/zenodo.10397664) |
| [A data-driven global flood forecasting system for medium to large rivers](https://www.nature.com/articles/s41598-024-59145-w) | Scientific Reports | 2024 | [Full text](https://pmc.ncbi.nlm.nih.gov/articles/PMC11026504/) |
| [Towards learning universal, regional, and local hydrological behaviors via machine learning applied to large-sample datasets](https://doi.org/10.5194/hess-23-5089-2019) | HESS | 2019 | [Code](https://github.com/kratzert/ealstm_regional_modeling) |
| [Rainfall–runoff modelling using Long Short-Term Memory (LSTM) networks](https://hess.copernicus.org/articles/22/6005/2018/) | HESS | 2018 | [PDF](https://hess.copernicus.org/articles/22/6005/2018/hess-22-6005-2018.pdf) |

## Land surface and ecosystems

These papers link meteorological forcing to soil moisture, temperature and the exchange of carbon, water and energy between land and the atmosphere.

| Paper | Venue | Year | Resources |
|:---|:---|---:|:---|
| [ClimaLand: A Land Surface Model Designed to Enable Data-Driven Parameterizations](https://doi.org/10.1029/2025MS005118) | JAMES | 2026 | [Code](https://github.com/CliMA/ClimaLand.jl) |
| [Differentiable land model reveals global environmental controls on latent ecological functions](https://www.nature.com/articles/s41467-026-73395-4) | Nature Communications | 2026 | [Code](https://github.com/JianingFang/DifferLand_Global) · [Data](https://doi.org/10.5281/zenodo.13984225) |
| [A deep learning-based land-atmosphere coupled model for heatwave prediction](https://www.nature.com/articles/s41612-025-01311-6) | npj Climate and Atmospheric Science | 2026 | [Preprint](https://doi.org/10.21203/rs.3.rs-7484832/v1) |
| [Zero-Shot Forecasting of In-Situ Soil Moisture and Temperature with a Time-Series Foundation Model](https://www.climatechange.ai/papers/neurips2026/104) | NeurIPS CCAI Workshop | 2026 | [arXiv](https://arxiv.org/abs/2610.30971) |
| [TerraMoisture: satellite foundation-model embeddings reveal global root-zone soil moisture dynamics across space and time](https://arxiv.org/abs/2612.14734) | arXiv | 2026 | [Code](https://github.com/prajzwal08/terramoisture) · [Sample data + weights](https://github.com/prajzwal08/terramoisture/releases/tag/v1.0) |
| [Hapi: A Multivariable Land-Surface Transformer for Medium-Range Hydrological Forecasting at Continental Scale](https://arxiv.org/abs/2609.22702) | arXiv | 2026 | [PDF](https://arxiv.org/pdf/2609.22702) |
| [JAX-CanVeg: A Differentiable Land Surface Model](https://doi.org/10.1029/2024WR038116) | Water Resources Research | 2025 | [Code](https://github.com/pnnl/JAX-CanVeg) · [Data](https://github.com/pnnl/JAX-CanVeg/tree/main/data) |
| [StefaLand: An Efficient Geoscience Foundation Model That Improves Dynamic Land-Surface Predictions](https://arxiv.org/abs/2509.17942) | arXiv | 2025 | [PDF](https://arxiv.org/pdf/2509.17942) |

[Back to the collection](../README.md#collection) · [Suggest a paper](../README.md#contributing)
