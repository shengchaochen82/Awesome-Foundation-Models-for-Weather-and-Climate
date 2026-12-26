[← Collection](../README.md#collection) · [Full index](catalog.csv)

# Foundation models and global forecasts

These papers cover models that transfer across tasks, forecast global weather or simulate the climate. Years follow the cited editions. Some code releases cover inference only. A dash means no separate resource was verified.

[Generalist models](#generalist-and-pretrained-models) · [Global forecasts](#global-weather-forecasts) · [Observations](#observations-and-data-assimilation) · [Hybrid models](#physics-and-hybrid-forecasting) · [Ensembles and subseasonal forecasts](#ensemble-and-subseasonal-forecasts) · [Climate simulations](#climate-and-coupled-earth-system-models)

## Generalist and pretrained models

| Model | Paper | Venue | Resources |
|:---|:---|:---|:---|
| NIVA | [NIVA: A Multimodal Foundation Model for Actionable Earth System Intelligence](https://arxiv.org/abs/2606.28546) | arXiv 2026 | — |
| ESFM | [Earth System Foundation Model (ESFM): A unified framework for heterogeneous data integration and forecasting](https://arxiv.org/abs/2605.00850) | arXiv 2026 | [Code](https://github.com/swiss-ai/ESFM) · [Weights](https://huggingface.co/ESFM) |
| Aurora | [A foundation model for the Earth system](https://www.nature.com/articles/s41586-025-09005-y) | Nature 2025 | [Code](https://github.com/microsoft/aurora) · [Weights](https://huggingface.co/microsoft/aurora) |
| WeatherGFM | [WeatherGFM: Learning a Weather Generalist Foundation Model via In-context Learning](https://proceedings.iclr.cc/paper_files/paper/2025/hash/c897d8f3be030344949de9bd93d8274e-Abstract-Conference.html) | ICLR 2025 | [Code](https://github.com/xiangyu-mm/WeatherGFM) · [Weights](https://huggingface.co/xiangyu556677/WeatherGFM) |
| Climate in a Bottle (cBottle) | [Climate in a Bottle: Towards a Generative Foundation Model for the Kilometer-Scale Global Atmosphere](https://arxiv.org/abs/2505.06474) | arXiv 2025 | [Code](https://github.com/NVlabs/cBottle) · [Weights](https://catalog.ngc.nvidia.com/orgs/nvidia/teams/earth-2/models/cbottle) |
| Prithvi WxC | [Prithvi WxC: Foundation Model for Weather and Climate](https://arxiv.org/abs/2409.13598) | arXiv 2024 | [Code](https://github.com/team-odsi/Prithvi-WxC) · [Weights](https://huggingface.co/ibm-nasa-geospatial/Prithvi-WxC-1.0-2300M) |
| OceanGPT | [OceanGPT: A Large Language Model for Ocean Science Tasks](https://aclanthology.org/2024.acl-long.184/) | ACL 2024 | [Code](https://github.com/OceanGPT/OceanGPT) · [Weights](https://huggingface.co/zjunlp/OceanGPT-basic-7B-v0.1) |
| WeatherFormer (encoder) | [WeatherFormer: A Pretrained Encoder Model for Learning Robust Weather Representations from Small Datasets](https://arxiv.org/abs/2405.17455) | arXiv 2024 | — |
| ClimaX | [ClimaX: A foundation model for weather and climate](https://proceedings.mlr.press/v202/nguyen23a.html) | ICML 2023 | [Code](https://github.com/microsoft/ClimaX) · [Project](https://microsoft.github.io/ClimaX/) |
| W-MAE | [W-MAE: Pre-trained weather model with masked autoencoder for multi-variable weather forecasting](https://arxiv.org/abs/2304.08754) | arXiv 2023 | [Code](https://github.com/Gufrannn/W-MAE) |
| AtmoRep | [AtmoRep: A stochastic model of atmosphere dynamics using large scale representation learning](https://arxiv.org/abs/2308.13280) | arXiv 2023 | [Code](https://github.com/clessig/atmorep) · [Weights](https://datapub.fz-juelich.de/atmorep/trained-models.html) |

## Global weather forecasts

| Model | Paper | Venue | Resources |
|:---|:---|:---|:---|
| YanTian (Searth Transformer) | [Searth Transformer: A Transformer Architecture Incorporating Earth's Geospheric Physical Priors for Global Mid-Range Weather Forecasting](https://arxiv.org/abs/2601.09467) | arXiv 2026 | — |
| FastNet 2.0 | [Technical overview and architecture of the FastNet Machine Learning weather prediction model, version 2.0 (global deterministic)](https://arxiv.org/abs/2612.26768) | arXiv 2026 | — |
| AICON | [AICON: An operational global machine learning weather forecasting model](https://arxiv.org/abs/2608.24651) | arXiv 2026 | — |
| ARROW | [ARROW: An Adaptive Rollout and Routing Method for Global Weather Forecasting](https://proceedings.iclr.cc/paper_files/paper/2026/hash/59fb5cf4683eaec4c56918a69637c9d2-Abstract-Conference.html) | ICLR 2026 | [Code](https://github.com/decisionintelligence/ARROW) |
| Aurora, GraphCast and Pangu-Weather (scaling) | [Scaling Laws of Global Weather Models](https://proceedings.mlr.press/v306/yu26r.html) | ICML 2026 | [Code](https://github.com/spcl/scaling-laws-weather-model) |
| FengWu | [The operational medium-range deterministic weather forecasting can be extended beyond a 10-day lead time](https://www.nature.com/articles/s43247-025-02502-y) | Communications Earth & Environment 2025 | [Code](https://github.com/OpenEarthLab/FengWu) · [Weights](https://github.com/OpenEarthLab/FengWu#downloading-trained-models) |
| OneForecast | [OneForecast: A Universal Framework for Global and Regional Weather Forecasting](https://proceedings.mlr.press/v267/gao25r.html) | ICML 2025 | [Code](https://github.com/YuanGao-YG/OneForecast) · [Weights](https://huggingface.co/YuanGao-YG/OneForecast) |
| WeatherMesh-3 | [WeatherMesh-3: Fast and accurate operational global weather forecasting](https://arxiv.org/abs/2503.22235) | arXiv 2025 | — |
| Stormer | [Scaling transformer neural networks for skillful and reliable medium-range weather forecasting](https://proceedings.neurips.cc/paper_files/paper/2024/hash/7f19b99e63762d20e9df91144056f1ee-Abstract-Conference.html) | NeurIPS 2024 | [Code](https://github.com/tung-nd/stormer) · [Weights](https://huggingface.co/tungnd/stormer) |
| WeatherFormer (space-time Transformer) | [WeatherFormer: Empowering Global Numerical Weather Forecasting with Space-Time Transformer](https://arxiv.org/abs/2409.16321) | arXiv 2024 | — |
| FuXi-2.0 | [FuXi-2.0: Advancing machine learning weather forecasting model for practical applications](https://arxiv.org/abs/2409.07188) | arXiv 2024 | [Code](https://github.com/tpys/FuXi2) |
| AIFS (AIFS Single) | [AIFS – ECMWF's data-driven forecasting system](https://arxiv.org/abs/2406.01465) | arXiv 2024 | [Weights](https://huggingface.co/ecmwf/aifs-single-1.0) |
| FengWu-GHR | [FengWu-GHR: Learning the Kilometer-scale Medium-range Global Weather Forecasting](https://arxiv.org/abs/2402.00059) | arXiv 2024 | — |
| GraphCast (WeatherNext 1 Graph) | [Learning skillful medium-range global weather forecasting](https://www.science.org/doi/10.1126/science.adi2336) | Science 2023 | [Code](https://github.com/google-deepmind/weathernext/tree/main/weathernext/weathernext1_graph) · [Weights](https://console.cloud.google.com/storage/browser/dm_graphcast/graphcast/params) |
| FuXi | [FuXi: a cascade machine learning forecasting system for 15-day global weather forecast](https://www.nature.com/articles/s41612-023-00512-1) | npj Climate and Atmospheric Science 2023 | [Code](https://github.com/tpys/FuXi) · [Weights](https://zenodo.org/records/10401602) |
| SFNO (FourCastNet 2) | [Spherical Fourier Neural Operators: Learning Stable Dynamics on the Sphere](https://proceedings.mlr.press/v202/bonev23a.html) | ICML 2023 | [Code](https://github.com/NVIDIA/makani) |
| Pangu-Weather | [Accurate medium-range global weather forecasting with 3D neural networks](https://www.nature.com/articles/s41586-023-06185-3) | Nature 2023 | [Code](https://github.com/198808xc/Pangu-Weather) · [Weights](https://github.com/198808xc/Pangu-Weather#downloading-trained-models) |
| FourCastNet (AFNO) | [FourCastNet: A Global Data-driven High-resolution Weather Model using Adaptive Fourier Neural Operators](https://arxiv.org/abs/2202.11214) | arXiv 2022 | [Code](https://github.com/NVlabs/FourCastNet) |

## Observations and data assimilation

| Model | Paper | Venue | Resources |
|:---|:---|:---|:---|
| FuXiWeather2 | [FuXiWeather2: Learning accurate atmospheric state estimation for operational global weather forecasting](https://arxiv.org/abs/2603.15358) | arXiv 2026 | — |
| WeatherDreamer | [WeatherDreamer: Learning a World Model from Multimodal Earth Observations](https://arxiv.org/abs/2611.18393) | arXiv 2026 | — |
| AIFS-DOP | [AIFS-DOP: End-to-End Medium-Range Weather Prediction from Observations Alone with Machine Learning](https://arxiv.org/abs/2606.19093) | arXiv 2026 | — |
| FuXi Weather | [A data-to-forecast machine learning system for global weather](https://www.nature.com/articles/s41467-025-62024-1) | Nature Communications 2025 | [Code](https://zenodo.org/records/15762985) |
| Aardvark Weather | [End-to-end data-driven weather prediction](https://www.nature.com/articles/s41586-025-08897-0) | Nature 2025 | [Code](https://github.com/anna-allen/aardvark-weather-public) · [Weights](https://huggingface.co/datasets/av555/aardvark-weather/tree/main/trained_model) |
| DAWP | [DAWP: A framework for global observation forecasting via Data Assimilation and Weather Prediction in satellite observation space](https://proceedings.neurips.cc/paper_files/paper/2025/hash/da8a39bc39ae1c89dd6ebb1e3bcbb3f3-Abstract-Conference.html) | NeurIPS 2025 | — |
| GraphDOP | [GraphDOP: Towards skilful data-driven medium-range weather forecasts learnt and initialised directly from observations](https://arxiv.org/abs/2412.15687) | arXiv 2024 | — |
| FengWu-4DVar | [Towards a Self-contained Data-driven Global Weather Forecasting Framework](https://proceedings.mlr.press/v235/xiao24a.html) | ICML 2024 | [Code](https://github.com/OpenEarthLab/FengWu-4DVar) |
| EarthNet | [Global atmospheric data assimilation with multi-modal masked autoencoders](https://arxiv.org/abs/2407.11696) | arXiv 2024 | [Code](https://github.com/myzeus/earthnet) · [Weights](https://github.com/myzeus/earthnet#download-data-and-model-weights) |

## Physics and hybrid forecasting

| Model | Paper | Venue | Resources |
|:---|:---|:---|:---|
| JCM-NN | [JCM-NN: Online Training of a Neural Network Convection Emulator Through the Dynamics and Physics of a Differentiable General Circulation Model](https://arxiv.org/abs/2612.31711) | arXiv 2026 | [Code](https://github.com/Alanhan1993/rescu-jcm-online-training) |
| DeepPrim | [DeepPrim: a Physics-Driven 3D Short-term Weather Forecaster via Primitive Equation Learning](https://proceedings.iclr.cc/paper_files/paper/2026/hash/6731db46a0acc56bec1e149604bbb0c6-Abstract-Conference.html) | ICLR 2026 | [Code](https://github.com/DAMO-DI-ML/DeepPrim) |
| NeuralGCM (hierarchical evaluation) | [Hierarchical Testing of a Hybrid Machine Learning-Physics Global Atmosphere Model](https://agupubs.onlinelibrary.wiley.com/doi/10.1029/2025AV002075) | AGU Advances 2026 | — |
| Neural semi-Lagrangian model | [Learning to Advect: A Neural Semi-Lagrangian Architecture for Weather Forecasting](https://arxiv.org/abs/2601.21151) | arXiv 2026 | — |
| WeatherGFT | [Generalizing Weather Forecast to Fine-grained Temporal Scales via Physics-AI Hybrid Modeling](https://proceedings.neurips.cc/paper_files/paper/2024/hash/298c3e32d7d402189444be2ff5d19979-Abstract-Conference.html) | NeurIPS 2024 | [Code](https://github.com/black-yt/WeatherGFT) · [Weights](https://drive.google.com/drive/folders/1fZlr0LS3aFJAym79ojn3njYiUhtdzKF6?usp=sharing) |
| ClimODE | [ClimODE: Climate and Weather Forecasting with Physics-informed Neural ODEs](https://proceedings.iclr.cc/paper_files/paper/2024/hash/21f3c05fc5afcaebd8a71d7e98a1b171-Abstract-Conference.html) | ICLR 2024 | [Code](https://github.com/Aalto-QuML/ClimODE) |

## Ensemble and subseasonal forecasts

| Model | Paper | Venue | Resources |
|:---|:---|:---|:---|
| WeatherNext 3 | [WeatherNext 3: Increasing resolution and performance of global weather models with raw observations](https://arxiv.org/abs/2609.03582) | arXiv 2026 | [Project](https://deepmind.google/science/weathernext/) |
| Marchuk | [Marchuk: Efficient Global Weather Forecasting from Mid-Range to Sub-Seasonal Scales via Flow Matching](https://arxiv.org/abs/2603.24428) | arXiv 2026 | [Code](https://github.com/v-gen-ai/Marchuk) · [Weights](https://huggingface.co/v-gen-ai/Marchuk) |
| AIFS-CRPS (AIFS ENS) | [AIFS-CRPS: ensemble forecasting using a model trained with a loss function based on the continuous ranked probability score](https://www.nature.com/articles/s44387-026-00073-7) | npj Artificial Intelligence 2026 | [Weights](https://huggingface.co/ecmwf/aifs-ens-1.0) |
| Rescene-S2S | [Enhancing global subseasonal forecasts with the multi-clock generative model Rescene-S2S](https://arxiv.org/abs/2612.05767) | arXiv 2026 | — |
| VistaCast | [VistaCast: Global Subseasonal-to-Seasonal Weather Forecasting with One-Step Generative Ensembles](https://arxiv.org/abs/2611.41660) | arXiv 2026 | [Code](https://github.com/CaspianHou18/VistaCast) |
| S2S-JEPA | [S2S-JEPA: Predicting the Predictable at Subseasonal-to-Seasonal Timescales](https://arxiv.org/abs/2610.03106) | arXiv 2026 | — |
| TianXing-S2S | [Skillful subseasonal-to-seasonal ensemble forecasting with a multi-sphere coupled probabilistic model](https://www.nature.com/articles/s41612-026-01572-9) | npj Climate and Atmospheric Science 2026 | — |
| GEM-3 | [Timestep-Conditioned Transformers for Global Weather Forecasting](https://arxiv.org/abs/2608.06241) | arXiv 2026 | — |
| U-Cast | [U-Cast: A Surprisingly Simple and Efficient Frontier Probabilistic AI Weather Forecaster](https://proceedings.mlr.press/v306/ruhling-cachay26a.html) | ICML 2026 | [Code](https://github.com/Rose-STL-Lab/u-cast) · [Weights](https://huggingface.co/salv47/u-cast) |
| ReST | [Deep learning with spatio-temporal conditioning improves global subseasonal precipitation forecasts](https://www.nature.com/articles/s41612-026-01430-8) | npj Climate and Atmospheric Science 2026 | — |
| TianQuan-S2S (TianQuan-Climate) | [TianQuan-S2S: A Subseasonal-to-Seasonal Global Weather Model via Incorporate Climatology State](https://proceedings.iclr.cc/paper_files/paper/2026/hash/ad15848baa3932c0d2deabf0e11d1dcd-Abstract-Conference.html) | ICLR 2026 | [Project](https://github.com/zhangminglang42/TianQuan) |
| GenCast (seasonal) | [Seasonal forecasting using the GenCast probabilistic machine learning model](https://link.springer.com/article/10.1007/s00382-026-08077-4) | Climate Dynamics 2026 | — |
| FuXi-ENS | [FuXi-ENS: A machine learning model for efficient and accurate ensemble weather prediction](https://www.science.org/doi/10.1126/sciadv.adu2854) | Science Advances 2025 | [Code](https://github.com/tpys/FuXi-ENS) · [Weights](https://zenodo.org/records/15124541) |
| FourCastNet 3 (FCN3) | [FourCastNet 3: A geometric approach to probabilistic machine-learning weather forecasting at scale](https://arxiv.org/abs/2507.12144) | arXiv 2025 | [Code](https://github.com/NVIDIA/makani) · [Weights](https://huggingface.co/nvidia/fourcastnet3) |
| WeatherNext 2 (FGN) | [Skillful joint probabilistic weather forecasting from marginals](https://arxiv.org/abs/2506.10772) | arXiv 2025 | [Code](https://github.com/google-deepmind/weathernext/tree/main/weathernext/weathernext2) · [Weights](https://console.cloud.google.com/storage/browser/dm_graphcast/weathernext2/params) |
| GenCast (WeatherNext 1 Gen) | [Probabilistic weather forecasting with machine learning](https://www.nature.com/articles/s41586-024-08252-9) | Nature 2025 | [Code](https://github.com/google-deepmind/weathernext/tree/main/weathernext/weathernext1_gen) · [Weights](https://console.cloud.google.com/storage/browser/dm_graphcast/gencast/params) |
| ERDM | [Elucidated Rolling Diffusion Models for Probabilistic Forecasting of Complex Dynamics](https://proceedings.neurips.cc/paper_files/paper/2025/hash/02cf868040aa0f0a1e1121cf255fdcfb-Abstract-Conference.html) | NeurIPS 2025 | — |
| TelePiT | [Physics-Informed Teleconnection-Aware Transformer for Global Subseasonal-to-Seasonal Forecasting](https://arxiv.org/abs/2506.08049) | arXiv 2025 | [Code](https://github.com/tfeilyu/TelePiT) · [Weights](https://drive.google.com/drive/folders/1YQyO_IxeQ6iJuQ0oLF1jLVqnsP6HLD1M?usp=sharing) |
| CoDiCast | [CoDiCast: Conditional Diffusion Model for Global Weather Forecasting with Uncertainty Quantification](https://www.ijcai.org/proceedings/2025/1095) | IJCAI 2025 | [Code](https://github.com/JimengShi/CoDiCast) |
| Continuous ensemble forecasting | [Continuous Ensemble Weather Forecasting with Diffusion models](https://proceedings.iclr.cc/paper_files/paper/2025/hash/424403b4d2553f16d8ad11635a8214b3-Abstract-Conference.html) | ICLR 2025 | [Code](https://github.com/martinandrae/Continuous-Ensemble-Forecasting) |
| CirT | [CirT: Global Subseasonal-to-Seasonal Forecasting with Geometry-inspired Transformer](https://proceedings.iclr.cc/paper_files/paper/2025/hash/fc5a1845bee1f5405ef99ba25c2d44e1-Abstract-Conference.html) | ICLR 2025 | [Code](https://github.com/compasszzn/CirT) |
| FuXi-S2S | [A machine learning model that outperforms conventional global subseasonal forecast models](https://www.nature.com/articles/s41467-024-50714-1) | Nature Communications 2024 | [Code](https://github.com/tpys/FuXi-S2S) · [Weights](https://zenodo.org/records/15718402) |
| FengWu-W2S | [FengWu-W2S: A deep learning model for seamless weather-to-subseasonal forecast of global atmosphere](https://arxiv.org/abs/2411.10191) | arXiv 2024 | — |
| DGDM | [Probabilistic Weather Forecasting with Deterministic Guidance-based Diffusion Model](https://www.ecva.net/papers/eccv_2024/papers_ECCV/html/4326_ECCV_2024_paper.php) | ECCV 2024 | [Code](https://github.com/DongGeun-Yoon/DGDM) |

## Climate and coupled Earth system models

| Model | Paper | Venue | Resources |
|:---|:---|:---|:---|
| HiRO-ACE | [HiRO-ACE: Fast and Skillful AI Emulation and Downscaling Trained on a 3 km Global Storm-Resolving Model](https://agupubs.onlinelibrary.wiley.com/doi/10.1029/2026MS005870) | JAMES 2026 | [Code](https://github.com/ai2cm/ace) · [Weights](https://huggingface.co/allenai/HiRO-ACE) |
| Stochastic SamudrACE | [Stochastic Emulation of a Fully Coupled Preindustrial E3SMv3 Simulation](https://arxiv.org/abs/2608.10277) | arXiv 2026 | [Code](https://github.com/ai2cm/ace) |
| SamudrACE | [SamudrACE: Fast and Accurate Coupled Climate Modeling With 3D Ocean and Atmosphere Emulators](https://agupubs.onlinelibrary.wiley.com/doi/10.1029/2025GL119340) | Geophysical Research Letters 2026 | [Code](https://github.com/ai2cm/ace) · [Weights](https://huggingface.co/allenai/SamudrACE-CM4-piControl) |
| NeuralGCM (precipitation) | [Neural general circulation models for modeling precipitation](https://www.science.org/doi/10.1126/sciadv.adv6891) | Science Advances 2026 | [Code](https://github.com/neuralgcm/neuralgcm) · [Weights](https://github.com/neuralgcm/neuralgcm/blob/main/docs/checkpoints.md) |
| GCMagicc v1 | [GCMagicc v1: a fast generative emulator for multivariate climate-impact ensembles](https://arxiv.org/abs/2609.08383) | arXiv 2026 | [Code](https://github.com/maltemeinshausen/GCMagicc_v1_manuscript) |
| MIT EarthSampler | [Score-Based Generative Emulation of Impact-Relevant Earth System Model Outputs](https://agupubs.onlinelibrary.wiley.com/doi/10.1029/2025MS005558) | JAMES 2026 | [Code](https://github.com/shahineb/mit-earthsampler) |
| ACE2-NEMO | [ACE2-NEMO: Coupling an ML atmospheric emulator to a full-depth dynamical ocean model](https://arxiv.org/abs/2603.28704) | arXiv 2026 | [Code](https://github.com/bobbyantonio/ace2_nemo_coupler) |
| GraphDOP (coupled) | [Learning Coupled Earth System Dynamics with GraphDOP](https://arxiv.org/abs/2510.20416) | arXiv 2025 | — |
| ACE2-SOM | [ACE2-SOM: Coupling an ML Atmospheric Emulator to a Slab Ocean and Learning the Sensitivity of Climate to Changed CO₂](https://agupubs.onlinelibrary.wiley.com/doi/10.1029/2024JH000575) | JGR: Machine Learning and Computation 2025 | [Code](https://github.com/ai2cm/ace) · [Weights](https://huggingface.co/allenai/ACE2-SOM) |
| ACE2 | [ACE2: accurately learning subseasonal to decadal atmospheric variability and forced responses](https://www.nature.com/articles/s41612-025-01090-0) | npj Climate and Atmospheric Science 2025 | [Code](https://github.com/ai2cm/ace) · [Weights](https://huggingface.co/allenai/ACE2-ERA5) |
| ACE2 (E3SMv3) | [Applying the ACE2 Emulator to SST Green's Functions for the E3SMv3 Global Atmosphere Model](https://agupubs.onlinelibrary.wiley.com/doi/10.1029/2025JH000774) | JGR: Machine Learning and Computation 2025 | [Code](https://github.com/ai2cm/ace) |
| DLESyM | [A Deep Learning Earth System Model for Efficient Simulation of the Observed Climate](https://agupubs.onlinelibrary.wiley.com/doi/10.1029/2025AV001706) | AGU Advances 2025 | [Code](https://github.com/AtmosSci-DLESM/DLESyM) |
| NeuralGCM | [Neural general circulation models for weather and climate](https://www.nature.com/articles/s41586-024-07744-y) | Nature 2024 | [Code](https://github.com/neuralgcm/neuralgcm) · [Weights](https://github.com/neuralgcm/neuralgcm/blob/main/docs/checkpoints.md) |
| ACE (E3SMv2) | [Application of the AI2 Climate Emulator to E3SMv2's Global Atmosphere Model, With a Focus on Precipitation Fidelity](https://agupubs.onlinelibrary.wiley.com/doi/10.1029/2024JH000136) | JGR: Machine Learning and Computation 2024 | [Code](https://github.com/ai2cm/ace) |
| Spherical DYffusion | [Probabilistic Emulation of a Global Climate Model with Spherical DYffusion](https://proceedings.neurips.cc/paper_files/paper/2024/hash/e6a11b618402617342f38f5b49430937-Abstract-Conference.html) | NeurIPS 2024 | [Code](https://github.com/Rose-STL-Lab/spherical-dyffusion) · [Weights](https://huggingface.co/salv47/spherical-dyffusion) |
| ACE (Ai2 Climate Emulator) | [ACE: A fast, skillful learned global atmospheric model for climate prediction](https://www.climatechange.ai/papers/neurips2023/14) | NeurIPS Climate Change AI workshop 2023 | [Code](https://github.com/ai2cm/ace) · [Weights](https://huggingface.co/allenai/ACE-climSST) |

[Back to the collection](../README.md#collection) · [Suggest a paper](../README.md#contributing)
