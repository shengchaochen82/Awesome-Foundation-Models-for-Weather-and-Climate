[← Collection](../README.md#collection) · [Full index](catalog.csv) · [Reading the tables](../README.md#reading-the-tables)

# Weather and climate applications

The papers here use station networks, forecast fields, scientific text and policy documents. For data access, see the [dataset and benchmark catalog](datasets.md).

[Stations and adaptation](#stations-and-adaptation) · [Graphs and regional forecasts](#graphs-and-regional-forecasts) · [Extremes](#extremes-and-forecast-verification) · [Climate](#seasonal-forecasting-and-climate) · [Energy](#weather-and-energy) · [Air quality](#air-quality-and-atmospheric-chemistry) · [Multimodal models](#multimodal-models-and-weather-reports) · [Climate text](#climate-text-and-policy) · [Surveys](#surveys-and-perspectives)

## Stations and adaptation

For a sequence of related approaches, start with MetePFL for federated prompting, FedPoD for location-aware aggregation and LM-Weather for on-device adapters.

| Paper | Venue | Year | Resources |
|:---|:---|---:|:---|
| [Federated Weather Modeling on Sensor Data](https://doi.org/10.1007/978-3-319-23519-6_1719-1) | Encyclopedia of GIS | 2026 | [arXiv](https://arxiv.org/abs/2605.00322) |
| [Station2Radar: Query-Conditioned Gaussian Splatting for Precipitation Field](https://proceedings.iclr.cc/paper_files/paper/2026/hash/b9a4215e2b23261056aeeba0f6f05371-Abstract-Conference.html) | ICLR | 2026 | [Code](https://github.com/seominseok0429/Station2Radar-Query-Conditioned-Gaussian-Splatting-for-Precipitation-Field-ICLR2026-) |
| [WeatherPEFT · Task-Adaptive Parameter-Efficient Fine-Tuning for Weather Foundation Models](https://proceedings.iclr.cc/paper_files/paper/2026/hash/4e6219cc3913fd508dbd7f3f6d90cd4e-Abstract-Conference.html) | ICLR | 2026 | [Code](https://github.com/ShileiCao/WeatherPEFT) |
| [A Station-Based Evaluation of Machine Learning-based Weather Forecasting Models in Northern Norway](https://arxiv.org/abs/2609.10564) | arXiv | 2026 | [Code](https://github.com/chensy618/WF-experiments) |
| [Adapting AI Weather Foundation Models to a Changing Climate](https://arxiv.org/abs/2611.27605) | arXiv | 2026 | [PDF](https://arxiv.org/pdf/2611.27605) |
| [StationPDE: Station-Oriented Surface PDE Learning for Multi-Station Multivariate Weather Forecasting](https://arxiv.org/abs/2609.22123) | arXiv | 2026 | [PDF](https://arxiv.org/pdf/2609.22123) |
| [TSSM: Triaxial State Space Model for Global Station Weather Forecasting with Temporal-Variable-Historical Modeling](https://arxiv.org/abs/2607.13101) | arXiv | 2026 | [PDF](https://arxiv.org/pdf/2607.13101) |
| [WeatherBridge: Forecast-Aware Multi-Source Input Adaptation for Pretrained Weather Forecasting Models](https://arxiv.org/abs/2610.14863) | arXiv | 2026 | [PDF](https://arxiv.org/pdf/2610.14863) |
| [WxFM-XL: Adapting Univariate Foundation Models to Multi-Station Weather Forecasting](https://arxiv.org/abs/2610.10057) | arXiv | 2026 | [PDF](https://arxiv.org/pdf/2610.10057) |
| [WSSM: Geographic-Enhanced Hierarchical State-Space Model for Global Station Weather Forecast](https://doi.org/10.1109/IGARSS55030.2025.11314061) | IGARSS | 2025 | [arXiv](https://arxiv.org/abs/2501.11238) |
| [FedPoD · Federated Prompt Learning for Weather Foundation Models on Devices](https://www.ijcai.org/proceedings/2024/638) | IJCAI | 2024 | [Code](https://github.com/shengchaochen82/FedPoD) · [arXiv](https://arxiv.org/abs/2305.14244) |
| [LM-Weather · Personalized Adapter for Large Meteorology Model on Devices: Towards Weather Foundation Models](https://papers.neurips.cc/paper_files/paper/2024/hash/9a2b834905136e2b67136df3183a9032-Abstract-Conference.html) | NeurIPS | 2024 | [Code](https://github.com/shengchaochen82/LM-Weather) · [arXiv](https://arxiv.org/abs/2405.20348) |
| [Corrformer · Interpretable weather forecasting for worldwide stations with a unified deep model](https://www.nature.com/articles/s42256-023-00667-9) | Nature Machine Intelligence | 2023 | [Code](https://github.com/thuml/Corrformer) |
| [MetePFL · Prompt Federated Learning for Weather Forecasting: Toward Foundation Models on Meteorological Data](https://www.ijcai.org/proceedings/2023/393) | IJCAI | 2023 | [Code](https://github.com/shengchaochen82/MetePFL) · [arXiv](https://arxiv.org/abs/2301.09152) |
| [Neural Networks for Postprocessing Ensemble Weather Forecasts](https://doi.org/10.1175/MWR-D-18-0187.1) | Monthly Weather Review | 2018 | [Code](https://github.com/slerch/ppnn) · [Data](https://doi.org/10.6084/m9.figshare.13516301.v1) |

## Graphs and regional forecasts

| Paper | Venue | Year | Resources |
|:---|:---|---:|:---|
| [STORM: Synergistic Cross-Scale Spatio-Temporal Modeling for Weather Forecasting](https://proceedings.iclr.cc/paper_files/paper/2026/hash/9ad996b5c45130de2bc00b60d8607904-Abstract-Conference.html) | ICLR | 2026 | [PDF](https://proceedings.iclr.cc/paper_files/paper/2026/file/9ad996b5c45130de2bc00b60d8607904-Paper-Conference.pdf) |
| [A diffusion-contrastive graph neural network with virtual nodes for wind nowcasting in unmonitored locations](https://doi.org/10.1016/j.jag.2026.105708) | International Journal of Applied Earth Observation and Geoinformation | 2026 | [Code](https://github.com/JieJieNiu/-Wind-Nowcasting-in-Unmonitored-Locations) · [Weights](https://github.com/JieJieNiu/-Wind-Nowcasting-in-Unmonitored-Locations/tree/main/trained_models) · [arXiv](https://arxiv.org/abs/2604.10328) |
| [Adaptive spatio-temporal graphs with self-supervised pretraining for multi-horizon weather forecasting](https://doi.org/10.1007/s40747-026-02284-6) | Complex & Intelligent Systems | 2026 | [arXiv](https://arxiv.org/abs/2511.00049) |
| [Observation-driven joint forecasts of urban weather and air pollution across China](https://arxiv.org/abs/2612.16758) | arXiv | 2026 | [Inference](https://github.com/AISky-forecast/aisky-oem) · [Weights](https://github.com/AISky-forecast/aisky-oem/tree/main/weights) |
| [Mesh Interpolation Graph Network for Dynamic and Spatially Irregular Global Weather Forecasting](https://proceedings.neurips.cc/paper_files/paper/2025/hash/23cf4f3fd33c2fb071fc40aee0ec2884-Abstract-Conference.html) | NeurIPS | 2025 | [Code](https://github.com/compasszzn/MIGN) · [Data](https://huggingface.co/datasets/compasszzn/MIGN) |
| [Improving medium-range ensemble weather forecasts with hierarchical ensemble transformers](https://doi.org/10.1175/AIES-D-23-0027.1) | AIES | 2024 | [arXiv](https://arxiv.org/abs/2303.17195) |
| [WeatherGNN: Exploiting Meteo- and Spatial-Dependencies for Local Numerical Weather Prediction Bias-Correction](https://www.ijcai.org/proceedings/2024/269) | IJCAI | 2024 | [PDF](https://www.ijcai.org/proceedings/2024/0269.pdf) |
| [Graph-based Neural Weather Prediction for Limited Area Modeling](https://www.climatechange.ai/papers/neurips2023/17) | NeurIPS CCAI Workshop | 2023 | [Code](https://github.com/mllam/neural-lam) · [arXiv](https://arxiv.org/abs/2309.17370) |
| [HiSTGNN: Hierarchical spatio-temporal graph neural network for weather forecasting](https://www.sciencedirect.com/science/article/abs/pii/S0020025523011659) | Information Sciences | 2023 | [Code](https://github.com/mb-Ma/HiSTGNN) · [Data](https://drive.google.com/drive/folders/1OeadhQKI7a2aQuOAX5EzAXcwOUSZV92f) |
| [Semi-Supervised Air Quality Forecasting via Self-Supervised Hierarchical Graph Neural Network](https://doi.org/10.1109/TKDE.2022.3149815) | IEEE TKDE | 2023 | [Code](https://github.com/usail-hkust/SSH-GNN) |
| [CNGAT: A Graph Neural Network Model for Radar Quantitative Precipitation Estimation](https://doi.org/10.1109/TGRS.2021.3120218) | IEEE TGRS | 2022 | — |
| [CLCRN · Conditional Local Convolution for Spatio-Temporal Meteorological Forecasting](https://ojs.aaai.org/index.php/AAAI/article/view/20711) | AAAI | 2022 | [Code](https://github.com/EDAPINENUT/CLCRN) · [Data](https://drive.google.com/drive/folders/1sPCg8nMuDa0bAWsHPwskKkPOzaVcBneD) |
| [GE-STDGN: a novel spatio-temporal weather prediction model based on graph evolution](https://link.springer.com/article/10.1007/s10489-021-02824-2) | Applied Intelligence | 2022 | [Code](https://github.com/fatekong/GE-STDGN) |
| [WeKG-MF: A Knowledge Graph of Observational Weather Data](https://doi.org/10.1007/978-3-031-11609-4_19) | ESWC Satellite Events | 2022 | [Code](https://github.com/Wimmics/weather-kg/tree/main/meteo) · [Data](https://doi.org/10.5281/zenodo.5925413) |
| [Forecasting Global Weather with Graph Neural Networks](https://arxiv.org/abs/2202.07575) | arXiv | 2022 | [Code (third-party)](https://github.com/openclimatefix/graph_weather) · [Inference](https://github.com/rkeisler/keisler-2022) |
| [Joint Air Quality and Weather Prediction Based on Multi-Adversarial Spatiotemporal Networks](https://doi.org/10.1609/aaai.v35i5.16529) | AAAI | 2021 | [Code](https://github.com/snksnc/MasterGNN) |
| [A Low Rank Weighted Graph Convolutional Approach to Weather Prediction](https://ieeexplore.ieee.org/document/8594887) | ICDM | 2018 | [Code](https://github.com/TylerPWilson/wgc-lstm) |

## Extremes and forecast verification

When comparing studies of forecast skill, check how each one defines an extreme, which lead times it scores and whether it evaluates a deterministic forecast or an ensemble.

| Paper | Venue | Year | Resources |
|:---|:---|---:|:---|
| [Can We Trust Evaluations of AI Weather Forecasts for Extremes? How Evaluation Protocols Shape Model Rankings](https://arxiv.org/abs/2610.31237) | NeurIPS TAE Workshop | 2026 | [Code](https://github.com/tobiasbiegert/weather-extremes-evaluation) |
| [Ensemble-Based Assimilation of Sounding Observations With AI Weather Models](https://agupubs.onlinelibrary.wiley.com/doi/10.1029/2026GL122153) | Geophysical Research Letters | 2026 | — |
| [High-resolution large ensemble for extreme precipitation forecasting with multiple AI weather models](https://www.nature.com/articles/s41612-026-01610-6) | npj Climate and Atmospheric Science | 2026 | [Code](https://github.com/CW3E/West-WRF-AI-Ensemble) · [Data](https://doi.org/10.5281/zenodo.22134730) |
| [On the Predictive Skill of Artificial Intelligence–Based Weather Models for Extreme Events Using Uncertainty Quantification](https://doi.org/10.1175/AIES-D-25-0113.1) | AIES | 2026 | [arXiv](https://arxiv.org/abs/2511.17176) |
| [Physics-based models outperform AI weather forecasts of record-breaking extremes](https://doi.org/10.1126/sciadv.aec1433) | Science Advances | 2026 | [Code](https://github.com/Zhongwei-Zhang/Extrapolation_AI_weather_models) · [arXiv](https://arxiv.org/abs/2508.15724) |
| [Residual-Guided Multi-Resolution Refinement of Foundation Models: A Case Study in Drought Forecasting](https://proceedings.mlr.press/v306/gao26p.html) | ICML | 2026 | [Code](https://github.com/Wentao-Gao/RGMR_implementation) |
| [‘What is a realistic forecast?’ Assessing data-driven weather forecasts, a journey from verification to falsification](https://doi.org/10.1088/2515-7620/ae9f1f) | Environmental Research Communications | 2026 | [arXiv](https://arxiv.org/abs/2602.00622) |
| [A Graph Neural Network for Global Daily Fire Radiative Power Prediction at Medium-Range Lead Times](https://arxiv.org/abs/2610.11022) | arXiv | 2026 | [Code](https://doi.org/10.5281/zenodo.23196414) |
| [Beyond the record: evaluating probabilistic AI weather forecasts deep in the tail](https://arxiv.org/abs/2610.25545) | arXiv | 2026 | [Code](https://github.com/Cas-Dec/probex) |
| [Comparing Data-Driven and Numerical Weather Prediction Forecasts of Extreme Weather: A Review](https://arxiv.org/abs/2611.23863) | arXiv | 2026 | [PDF](https://arxiv.org/pdf/2611.23863) |
| [Do AI weather models miss extremes?](https://arxiv.org/abs/2608.09972) | arXiv | 2026 | [Code](https://github.com/juaAI/aiweather-extremes) · [Data](https://github.com/juaAI/aiweather-extremes/tree/main/data/derived) |
| [FireWatch: Dense Spatiotemporal Survival Prediction of Wildfires](https://arxiv.org/abs/2612.31316) | arXiv | 2026 | [PDF](https://arxiv.org/pdf/2612.31316) |
| [Probabilistic AI models outperform numerical weather prediction models on record breaking heat extremes](https://arxiv.org/abs/2610.20519) | arXiv | 2026 | [PDF](https://arxiv.org/pdf/2610.20519) |
| [Rigorous uncertainty quantification of probabilistic AI weather forecasts with conformal prediction](https://arxiv.org/abs/2606.19642) | arXiv | 2026 | [PDF](https://arxiv.org/pdf/2606.19642) |
| [Uncertainty-Aware End-to-End AI Weather Forecasting: Disentangling Observation and Model Contributions](https://arxiv.org/abs/2608.30795) | arXiv | 2026 | [Code](https://doi.org/10.5281/zenodo.24534696) |
| [FuXi-Extreme: Improving extreme rainfall and wind forecasts with diffusion model](https://doi.org/10.1007/s11430-023-1427-x) | Science China Earth Sciences | 2024 | [arXiv](https://arxiv.org/abs/2310.19822) |
| [Can Artificial Intelligence-Based Weather Prediction Models Simulate the Butterfly Effect?](https://agupubs.onlinelibrary.wiley.com/doi/10.1029/2023GL105747) | Geophysical Research Letters | 2023 | — |
| [Regional Heatwave Prediction Using Graph Neural Network and Weather Station Data](https://doi.org/10.1029/2023GL103405) | Geophysical Research Letters | 2023 | [Code](https://doi.org/10.5281/zenodo.7504753) |
| [TeleViT: Teleconnection-Driven Transformers Improve Subseasonal to Seasonal Wildfire Forecasting](https://openaccess.thecvf.com/content/ICCV2023W/AIHADR/html/Prapas_TeleViT_Teleconnection-Driven_Transformers_Improve_Subseasonal_to_Seasonal_Wildfire_Forecasting_ICCVW_2023_paper.html) | ICCV AIHADR Workshop | 2023 | [Code](https://github.com/Orion-AI-Lab/televit) · [Data](https://doi.org/10.5281/zenodo.8055879) |

## Seasonal forecasting and climate

| Paper | Venue | Year | Resources |
|:---|:---|---:|:---|
| [AI-informed model-analogs for understanding subseasonal-to-seasonal jet stream and North American temperature predictability](https://doi.org/10.1088/3049-4753/ae4805) | Machine Learning: Earth | 2026 | [Code](https://github.com/jlandsbe/S2S) · [arXiv](https://arxiv.org/abs/2506.14022) |
| [Forecasting the Future With Yesterday's Climate: Temperature Bias in AI Weather and Climate Models](https://doi.org/10.1029/2025GL119740) | Geophysical Research Letters | 2026 | [arXiv](https://arxiv.org/abs/2509.22359) |
| [Advancing subseasonal forecasting with machine learning](https://www.nature.com/articles/s41586-026-11126-x) | Nature | 2026 | [Code](https://github.com/mouatadid/pbc) · [arXiv](https://arxiv.org/abs/2604.16238) |
| [Benchmarking Regional Thermodynamic Trends in an AI Emulator, ACE2, and a Hybrid Model, NeuralGCM](https://doi.org/10.1029/2025GL120185) | Geophysical Research Letters | 2026 | [arXiv](https://arxiv.org/abs/2511.00274) |
| [Artificial intelligence pathways from weather to climate](https://arxiv.org/abs/2610.09770) | arXiv | 2026 | [PDF](https://arxiv.org/pdf/2610.09770) |
| [Causal Climate Emulation with Bayesian Filtering](https://proceedings.neurips.cc/paper_files/paper/2025/hash/81289d2fd2f9072fc293a2848d751475-Abstract-Conference.html) | NeurIPS | 2025 | [Data](https://doi.org/10.5281/zenodo.14773929) |
| [OmniCast: A Masked Latent Diffusion Model for Weather Forecasting Across Time Scales](https://proceedings.neurips.cc/paper_files/paper/2025/hash/fb0b57dfb8686c357f96e41b880ce7ed-Abstract-Conference.html) | NeurIPS | 2025 | [Code](https://github.com/tung-nd/omnicast) |
| [DK-STN: A Domain Knowledge Embedded Spatio-Temporal Network Model for MJO Forecast](https://arxiv.org/abs/2512.19506) | arXiv | 2025 | [PDF](https://arxiv.org/pdf/2512.19506) |
| [Convolutional GRU Network for Seasonal Prediction of the El Niño-Southern Oscillation](https://arxiv.org/abs/2306.10443) | arXiv | 2023 | [Code](https://github.com/LingdaWang/ConvGRU_ENSO_Forecast) |
| [ENSO-GTC: ENSO Deep Learning Forecast Model With a Global Spatial-Temporal Teleconnection Coupler](https://doi.org/10.1029/2022MS003132) | JAMES | 2022 | [Code](https://github.com/BrunoQin/ENSO-GTC) · [Data](https://github.com/BrunoQin/ENSO-GTC/tree/main/data) |
| [Deep learning for multi-year ENSO forecasts](https://www.nature.com/articles/s41586-019-1559-7) | Nature | 2019 | [Code](https://doi.org/10.5281/zenodo.3244463) |

## Weather and energy

These studies trace how uncertainty in wind, solar radiation and temperature propagates to power generation and demand. For the weather variables themselves, see [satellite and solar forecasting](forecasting.md#satellite-and-solar-forecasting).

| Paper | Venue | Year | Resources |
|:---|:---|---:|:---|
| [Probabilistic wind power forecasting with tree-based machine learning and weather ensembles](https://doi.org/10.1016/j.epsr.2026.113847) | Electric Power Systems Research | 2027 | [arXiv](https://arxiv.org/abs/2602.13010) |
| [WPBench: A Comprehensive Benchmark for Wind Power Forecasting](https://arxiv.org/abs/2609.24444) | ICDE (accepted) | 2027 | [PDF](https://arxiv.org/pdf/2609.24444) |
| [Probabilistic day-ahead forecasting of system-level renewable energy and electricity demand](https://www.nature.com/articles/s41467-026-69015-w) | Nature Communications | 2026 | [Code](https://github.com/gterren/caiso_power) |
| [Probabilistic Forecasting of Weather-Driven Faults in Electricity Networks: A Flexible Approach for Extreme and Nonextreme Events](https://doi.org/10.1080/00401706.2026.2649039) | Technometrics | 2026 | [Code](https://doi.org/10.5281/zenodo.18173632) · [arXiv](https://arxiv.org/abs/2603.01653) |
| [Combining Weather Forecast Aggregation and State-Space Models for Adaptive Probabilistic Electricity Load Forecasting](https://arxiv.org/abs/2609.17000) | arXiv | 2026 | [PDF](https://arxiv.org/pdf/2609.17000) |
| [Embedding Highly Localized Weather Conditions into Electricity Demand Forecasting through Deep Learning](https://arxiv.org/abs/2612.06335) | arXiv | 2026 | [Data](https://doi.org/10.5281/zenodo.20596761) |
| [Foundation-Style Pretraining for Scalable and Transferable Distributed PV Forecasting](https://arxiv.org/abs/2610.27763) | arXiv | 2026 | [PDF](https://arxiv.org/pdf/2610.27763) |
| [Multi-site Learning for Forecasting Day-Ahead Wind-Power Production for Onshore Wind Farms in Great Britain with Deep Neural Networks](https://arxiv.org/abs/2610.25370) | arXiv | 2026 | [PDF](https://arxiv.org/pdf/2610.25370) |
| [Tyan-WP: A Wind Power Foundation Model for Ultra-Short-Term Probabilistic Forecasting](https://arxiv.org/abs/2606.08630) | arXiv | 2026 | [PDF](https://arxiv.org/pdf/2606.08630) |
| [NICEᵏ Metrics: Unified and Multidimensional Framework for Evaluating Deterministic Solar Forecasting Accuracy](https://doi.org/10.1016/j.seta.2025.104588) | Sustainable Energy Technologies and Assessments | 2025 | [arXiv](https://arxiv.org/abs/2508.01457) |
| [Weather Foundation Model Enhanced Decentralized Photovoltaic Power Forecasting Through Spatio-temporal Knowledge Distillation](https://www.ijcai.org/proceedings/2025/1074) | IJCAI | 2025 | [PDF](https://www.ijcai.org/proceedings/2025/1074.pdf) |
| [A Weather Foundation Model for the Power Grid](https://arxiv.org/abs/2509.25268) | arXiv | 2025 | [PDF](https://arxiv.org/pdf/2509.25268) |

## Air quality and atmospheric chemistry

These studies use weather inputs to forecast pollutants or adapt pretrained models to atmospheric chemistry.

| Paper | Venue | Year | Resources |
|:---|:---|---:|:---|
| [Advancing operational global aerosol forecasting with machine learning](https://www.nature.com/articles/s41586-026-10234-y) | Nature | 2026 | [Inference](https://github.com/zhangxutao3/AI-GAMFS) · [Weights](https://huggingface.co/zhangxutao/AI-GAMFS) |
| [Cost-aware evaluation of time-series foundation models for urban air-quality and temperature forecasting](https://www.nature.com/articles/s41598-026-73372-3) | Scientific Reports | 2026 | — |
| [FuXi-Air: air quality forecasting based on emission-meteorology-pollutant multimodal machine learning](https://www.nature.com/articles/s44407-026-00061-w) | npj Clean Air | 2026 | [Inference + sample data](https://doi.org/10.5281/zenodo.15787801) |
| [AirMPA: A Meteorology-to-Pollution Adapter for Global Air Quality Forecasting](https://neurips.cc/virtual/2026/poster/154614) | NeurIPS | 2026 | [Code](https://github.com/yhWang0712/AirMPA) · [arXiv](https://arxiv.org/abs/2610.25797) |
| [Atmospheric Chemistry-Climate Modeling with an AI Foundation Model](https://arxiv.org/abs/2610.22555) | arXiv | 2026 | [Weights](https://doi.org/10.5281/zenodo.22855213) |
| [Global kilometer-scale air pollution forecasts warn people whom coarse grids hide](https://arxiv.org/abs/2610.25941) | arXiv | 2026 | [Code](https://github.com/AmmarKheder/Foehn) · [Weights](https://doi.org/10.5281/zenodo.24529900) |
| [Toward Mechanistic Interpretability of an AI Foundation Model Fine-Tuned for Atmospheric Chemistry](https://arxiv.org/abs/2607.20778) | arXiv | 2026 | [Weights](https://huggingface.co/hujason/aurorascope) |
| [AirGPT: pioneering the convergence of conversational AI with atmospheric science](https://www.nature.com/articles/s41612-025-01070-4) | npj Climate and Atmospheric Science | 2025 | [Code](https://github.com/acodercat/AirGPT) |

## Multimodal models and weather reports

| Paper | Venue | Year | Resources |
|:---|:---|---:|:---|
| [Omni-Weather: A Unified Multimodal Model for Weather Radar Understanding and Generation](https://proceedings.iclr.cc/paper_files/paper/2026/hash/0d094d83efa5ea99f86527ac7207e023-Abstract-Conference.html) | ICLR | 2026 | [Code](https://github.com/Zhouzone/OmniWeather) · [Weights](https://huggingface.co/akiwatanabe/Omni-Weather) |
| [Spectral-Aware Text-to-Time Series Generation with Billion-Scale Multimodal Meteorological Data](https://doi.org/10.1109/IJCNN69854.2026.11729135) | IJCNN | 2026 | [arXiv](https://arxiv.org/abs/2603.27135) |
| [Weather-R1: Logically Consistent Reinforcement Fine-Tuning for Multimodal Reasoning in Meteorology](https://doi.org/10.1109/ICASSP55912.2026.11462851) | ICASSP | 2026 | [Code](https://github.com/Marcowky/Weather-R1) · [Data](https://huggingface.co/datasets/Marco711/WeatherQA) · [Weights](https://huggingface.co/Marco711/Weather-R1) |
| [WeatherSyn: An Instruction Tuning MLLM For Weather Forecasting Report Generation](https://proceedings.mlr.press/v306/zheng26j.html) | ICML | 2026 | [Code](https://github.com/compasszzn/WeatherSyn) · [Data](https://huggingface.co/datasets/compasszzn/WSInstruct) · [Weights](https://huggingface.co/compasszzn/WeatherSynSFT) |
| [Zephyrus: An Agentic Framework for Weather Science](https://proceedings.iclr.cc/paper_files/paper/2026/hash/fdb68188032a5c58376029549000f5fc-Abstract-Conference.html) | ICLR | 2026 | [Code](https://github.com/Rose-STL-Lab/Zephyrus) · [Data](https://huggingface.co/datasets/Rose-STL-Lab/Zephyrus) · [arXiv](https://arxiv.org/abs/2510.04017) |
| [EarthAlign: Learning Language-Aligned Representations of Earth System Data](https://arxiv.org/abs/2610.14624) | arXiv | 2026 | [Code](https://github.com/mbzuai-oryx/EarthAlign) · [Data](https://huggingface.co/datasets/MBZUAI/EarthAlign) · [Weights](https://huggingface.co/datasets/MBZUAI/EarthAlign/tree/main/MeteoLIP) |
| [Zephyrus-R1: Agentic Reinforcement Learning for Weather Reporting](https://arxiv.org/abs/2610.25625) | arXiv | 2026 | [PDF](https://arxiv.org/pdf/2610.25625) |
| [Pixels and Predictions: Potential of GPT-4V in Meteorological Imagery Analysis and Forecast Communication](https://doi.org/10.1175/AIES-D-24-0029.1) | AIES | 2025 | [Full text](https://repository.library.noaa.gov/view/noaa/75165) |
| [RadarQA: Multi-modal Quality Analysis of Weather Radar Forecasts](https://proceedings.neurips.cc/paper_files/paper/2025/hash/beb667eee2fecb594dc3154950ef7aa4-Abstract-Conference.html) | NeurIPS | 2025 | [Code](https://github.com/hexmSeeU/RadarQA) |
| [A Modular LLM-Agent System for Transparent Multi-Parameter Weather Interpretation](https://arxiv.org/abs/2512.11819) | arXiv | 2025 | [PDF](https://arxiv.org/pdf/2512.11819) |
| [Exploring Multimodal AI Reasoning for Meteorological Forecasting from Skew-T Diagrams](https://arxiv.org/abs/2508.12198) | arXiv | 2025 | [Code](https://github.com/hunter3789/VLM-Skew-T) · [Data](https://osf.io/4n3uh/) · [Weights](https://github.com/hunter3789/VLM-Skew-T/tree/main/model/vlm_curriculum_image_2.2B) |
| [Generating Weather Comments from Meteorological Simulations](https://aclanthology.org/2021.eacl-main.125/) | EACL | 2021 | [Code](https://github.com/titech-nlp/pinpoint-weather) · [Data](https://github.com/titech-nlp/pinpoint-weather/tree/master/dataset) |
| [Probabilistic Generation of Weather Forecast Texts](https://aclanthology.org/N07-1021/) | NAACL | 2007 | [PDF](https://aclanthology.org/N07-1021.pdf) |

## Climate text and policy

| Paper | Venue | Year | Resources |
|:---|:---|---:|:---|
| [Climate Knowledge in Large Language Models](https://doi.org/10.1175/AIES-D-26-0017.1) | AIES | 2026 | [Code](https://github.com/CliDyn/geo_benchmark) |
| [Climatextract: A Systematic Prompt Evaluation For Climate Information Extraction](https://aclanthology.org/2026.climatenlp-1.3/) | ClimateNLP Workshop | 2026 | [PDF](https://aclanthology.org/2026.climatenlp-1.3.pdf) |
| [Evidence-Grounded Auditing of Identification Assumptions in Climate-Policy Causal Evaluations](https://aclanthology.org/2026.climatenlp-1.15/) | ClimateNLP Workshop | 2026 | [Code](https://github.com/yonghongzhang-io/ARGUS) · [Data](https://huggingface.co/datasets/yonghongzhang/ARGUS) |
| [Proportionate Responses: The Case for Small Language Models as Sustainable Expert Climate Policy Annotators](https://aclanthology.org/2026.climatenlp-1.21/) | ClimateNLP Workshop | 2026 | [PDF](https://aclanthology.org/2026.climatenlp-1.21.pdf) |
| [Who Warmed the Archives? LLMs Overestimate Historical Warmth](https://aclanthology.org/2026.climatenlp-1.4/) | ClimateNLP Workshop | 2026 | [PDF](https://aclanthology.org/2026.climatenlp-1.4.pdf) |
| [Climate-ModernBERT: Revisiting Corpus Composition for Domain-Adaptive Continued Pretraining](https://arxiv.org/abs/2609.07798) | arXiv | 2026 | [Code](https://github.com/ClimateModernBERT/ClimateModernBERT) · [Weights](https://huggingface.co/CMB-ClimateModernBERT) |
| [AI for Global Climate Cooperation: Modeling Global Climate Negotiations, Agreements, and Long-Term Cooperation in RICE-N](https://proceedings.mlr.press/v267/zhang25ce.html) | ICML | 2025 | [Code](https://github.com/mila-iqia/climate-cooperation-competition) |
| [Listen to the Context: Towards Faithful Large Language Models for Retrieval Augmented Generation on Climate Questions](https://aclanthology.org/2025.climatenlp-1.17/) | ClimateNLP Workshop | 2025 | [arXiv](https://arxiv.org/abs/2505.15633) |
| [Transforming adaptation tracking: benchmarking Transformer-based NLP approaches to retrieve adaptation-relevant information from climate policy text](https://aclanthology.org/2025.climatenlp-1.19/) | ClimateNLP Workshop | 2025 | [Weights](https://huggingface.co/jetskewur/ClimAdaptLM-I-chunk-classifier) |
| [Assessing Large Language Models on Climate Information](https://proceedings.mlr.press/v235/bulian24a.html) | ICML | 2024 | [arXiv](https://arxiv.org/abs/2405.19563) |
| [ClimateGPT: Towards AI Synthesizing Interdisciplinary Research on Climate Change](https://arxiv.org/abs/2401.09646) | arXiv | 2024 | [Weights](https://huggingface.co/eci-io/climategpt-7b) |
| [ChatClimate: Grounding conversational AI in climate science](https://www.nature.com/articles/s43247-023-01084-x) | Communications Earth & Environment | 2023 | [arXiv](https://arxiv.org/abs/2304.05510) |
| [Evaluating TCFD reporting—A new application of zero-shot analysis to climate-related financial disclosures](https://doi.org/10.1371/journal.pone.0288052) | PLOS ONE | 2023 | [Data](https://doi.org/10.1371/journal.pone.0288052.s001) · [arXiv](https://arxiv.org/abs/2302.00326) |
| [ClimateNLP: Analyzing Public Sentiment Towards Climate Change Using Natural Language Processing](https://arxiv.org/abs/2310.08099) | arXiv | 2023 | [PDF](https://arxiv.org/pdf/2310.08099) |
| [Enhancing Large Language Models with Climate Resources](https://arxiv.org/abs/2304.00116) | arXiv | 2023 | [PDF](https://arxiv.org/pdf/2304.00116) |
| [Fine-tuning ClimateBert transformer with ClimaText for the disclosure analysis of climate-related financial risks](https://arxiv.org/abs/2303.13373) | arXiv | 2023 | [PDF](https://arxiv.org/pdf/2303.13373) |
| [CliMedBERT: A Pre-trained Language Model for Climate and Health-related Text](https://www.climatechange.ai/papers/neurips2022/110) | NeurIPS CCAI Workshop | 2022 | [PDF](https://ccai-papers.s3.us-east-1.amazonaws.com/neurips2022/110/paper.pdf) |
| [ClimateBert: A Pretrained Language Model for Climate-Related Text](https://www.climatechange.ai/papers/aaaifss2022/12) | AAAI Fall Symposium | 2022 | [Code](https://github.com/ClimateBert/language-model) · [Weights](https://huggingface.co/climatebert/distilroberta-base-climate-f) · [arXiv](https://arxiv.org/abs/2110.12010) |
| [Machine-learning-based evidence and attribution mapping of 100,000 climate impact studies](https://www.nature.com/articles/s41558-021-01168-6) | Nature Climate Change | 2021 | [Code](https://doi.org/10.5281/zenodo.5327409) |

## Surveys and perspectives

The [original survey](https://arxiv.org/abs/2312.03014) covers weather and climate data types, tasks and architectures. These readings extend the discussion to model evaluation, interpretation and deployment.

| Paper | Venue | Year | Resources |
|:---|:---|---:|:---|
| [Bridging the weather and climate divide with artificial intelligence](https://www.nature.com/articles/s41467-026-75787-y) | Nature Communications | 2026 | [Full text](https://pmc.ncbi.nlm.nih.gov/articles/PMC13486488/) |
| [Deep Learning and Foundation Models for Weather Prediction: A Survey](https://ijcai.org/proceedings/2026/890) | IJCAI | 2026 | [Reading list](https://github.com/JimengShi/DL-Foundation-Models-Weather) · [arXiv](https://arxiv.org/abs/2501.06907) |
| [Foundation models in weather forecasting and the emerging role of LLM-based decision support: a critical review](https://www.nature.com/articles/s41612-026-01595-2) | npj Climate and Atmospheric Science | 2026 | — |
| [On the foundations of Earth foundation models](https://www.nature.com/articles/s43247-025-03127-x) | Communications Earth & Environment | 2026 | [Code](https://github.com/zhu-xlab/EarthFoundationModels) |
| [Machine learning is revolutionizing weather forecasting - the next step is a change in how we work](https://doi.org/10.1016/j.jemets.2026.100050) | Journal of the European Meteorological Society | 2026 | [arXiv](https://arxiv.org/abs/2606.25076) |
| [The rise of AI in weather and climate information and its impact on global inequality](https://www.nature.com/articles/s44168-026-00412-z) | npj Climate Action | 2026 | [arXiv](https://arxiv.org/abs/2603.05710) |
| [Can we intervene in a Deep Learning Weather Prediction Model? --- Opportunities and Perspectives](https://arxiv.org/abs/2612.16160) | arXiv | 2026 | [Code](https://github.com/philine-bommer/mistic) |
| [Interpretability of AI weather models via intermediate decoding](https://arxiv.org/abs/2610.24110) | arXiv | 2026 | [Code](https://github.com/MatthiasBey/intermediate-decoding) · [Data](https://github.com/MatthiasBey/intermediate-decoding/tree/main/data) |
| [Strategic Governance of AI Models in Earth Science](https://arxiv.org/abs/2610.10560) | arXiv | 2026 | [PDF](https://arxiv.org/pdf/2610.10560) |
| [Artificial intelligence for modeling and understanding extreme weather and climate events](https://www.nature.com/articles/s41467-025-56573-8) | Nature Communications | 2025 | [Full text](https://pmc.ncbi.nlm.nih.gov/articles/PMC11850610/) |
| [Early warning of complex climate risk with integrated artificial intelligence](https://www.nature.com/articles/s41467-025-57640-w) | Nature Communications | 2025 | [Full text](https://pmc.ncbi.nlm.nih.gov/articles/PMC11910612/) |
| [AI Foundation Models for Weather and Climate: Applications, Design, and Implementation](https://arxiv.org/abs/2309.10808) | arXiv | 2023 | [PDF](https://arxiv.org/pdf/2309.10808) |

[Back to the collection](../README.md#collection) · [Suggest a paper](../README.md#contributing)
