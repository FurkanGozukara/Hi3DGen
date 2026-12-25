<!-- SECOURSES:START -->
<div align="center">

# Hi3DGen App: Turn an Image Into a Detailed 3D Mesh Locally

**Create UV-unwrapped OBJ, GLB, PLY and STL meshes from one picture, several views or a whole folder with the SECourses Hi3DGen app for NVIDIA GPUs.**

<a href="https://www.patreon.com/posts/130766890"><img src="https://img.shields.io/badge/Patreon-Get%20the%20files-F96854?style=for-the-badge&amp;logo=patreon&amp;logoColor=white" alt="Hi3DGen Image to 3D Mesh Generator App: 1-Click Windows &amp; Cloud"></a>
<a href="https://furkangozukara.com/apps/hi3dgen-image-to-3d-mesh-generator-app-1-click-windows-cloud/"><img src="https://img.shields.io/badge/Guide-furkangozukara.com-0EA5E9?style=for-the-badge&amp;logo=readthedocs&amp;logoColor=white" alt="Guide on furkangozukara.com"></a>
<a href="https://www.youtube.com/watch?v=HjbD20B2C1g"><img src="https://img.shields.io/badge/YouTube-SECourses-C50C0C?style=for-the-badge&amp;logo=youtube&amp;logoColor=white" alt="SECourses video tutorial on YouTube"></a>
<a href="https://discord.com/servers/software-engineering-courses-secourses-772774097734074388"><img src="https://img.shields.io/badge/Discord-Community-5865F2?style=for-the-badge&amp;logo=discord&amp;logoColor=white" alt="SECourses Discord community"></a>

</div>

> [!IMPORTANT]
> **Made for SECourses Patreon members.** Get the 1-click installer, the files and every update from this Patreon post: **[Hi3DGen Image to 3D Mesh Generator App: 1-Click Windows & Cloud](https://www.patreon.com/posts/130766890)**
>
> Not a member, or want to use it in another way? Ask me through [the About page of furkangozukara.com](https://furkangozukara.com/about/).
>
> Built on: [Stable-X/Stable3DGen](https://github.com/Stable-X/Stable3DGen)

Hi3DGen first draws a normal map of your picture and then builds the 3D shape from it. This middle step keeps folds, engravings and sharp edges that other image to 3D models tend to smooth away. The app creates the shape only, without a colour texture.

This repository is the SECourses app for the model. On an RTX 5090 our dwarf example became a mesh of 344,622 faces in 1 minute. The Patreon installer sets up everything on Windows, RunPod or Massed Compute, and the app then works offline.

## What you get

- One image, 2 to 8 views of the same object, or a folder in one batch
- Every result saved as OBJ, GLB, PLY and STL together with its normal map
- Four images took 1 minute 42 seconds as a batch, against 4 minutes 8 seconds one at a time (RTX 5090)
- Polygon slider from 5 to 100%, presets and a parameter guide inside the app
- Cancel at any point, also in the middle of UV unwrapping

## 📺 Video tutorials

<table>
<tr>
<td width="50%" align="center" valign="top"><a href="https://www.youtube.com/watch?v=HjbD20B2C1g"><img src="https://img.youtube.com/vi/HjbD20B2C1g/maxresdefault.jpg" width="100%" alt="Hi3DGen: Turn One Image Into a Detailed 3D Mesh - Full Tutorial With a One-Click App"></a><br><a href="https://www.youtube.com/watch?v=HjbD20B2C1g"><b>Hi3DGen: Turn One Image Into a Detailed 3D Mesh - Full Tutorial With a One-Click App</b></a><br><a href="https://furkangozukara.com/videos/hi3dgen-full-tutorial-with-ultra-advanced-app-to-generate-the-very/">Chapters, notes and transcript</a></td>
</tr>
</table>

## 📖 Guides on furkangozukara.com

- [Hi3DGen Image to 3D Mesh Generator App: 1-Click Windows & Cloud](https://furkangozukara.com/apps/hi3dgen-image-to-3d-mesh-generator-app-1-click-windows-cloud/): Hi3DGen turns a single image into a detailed, UV-unwrapped 3D mesh on your own PC; on an RTX 5090 our dwarf example became a 344,622-face mesh in 1 minute.
- [Image to 3D Model with Local AI: Pixal3D vs TRELLIS.2 Tested](https://furkangozukara.com/guides/image-to-3d-model-ai-local/): Turn one photo into a 3D model on your own GPU: Pixal3D vs TRELLIS.2 in ComfyUI and our Hi3DGen app, tested with times, VRAM, print fixes and texturing.
- [Image to 3D Generation Apps](https://furkangozukara.com/topics/image-to-3d/): Generate 3D meshes from images: TRELLIS, TRELLIS 2, Hi3DGen, Hunyuan3D, TripoSR, TripoSF and SAM 3D Objects, with installers and tutorials.
- [Blender Full Course: 3D Modeling, Materials, Rendering & Animation (14 Lectures)](https://furkangozukara.com/playlists/blender-full-course-3d-modeling-materials-rendering-animation-14/): Learn Blender from zero with this free 14-lecture full course: 3D modeling, sculpting, materials, UVs, lighting, rendering, Geometry Nodes, rigging.
- [Best Local AI Image Upscaler: SeedVR2, SUPIR, Upscayl Tested](https://furkangozukara.com/guides/best-ai-image-upscaler-local/): Two photos and two screenshots on one RTX 5090: SeedVR2 kept photos closest, UltraSharpV2 every letter, Upscayl is the easy app. Free steps, times, VRAM.

## 🧩 Related SECourses apps and posts

- **[TRELLIS 2 App: Image to 3D Mesh & Texture With UniRig Auto Rigging](https://www.patreon.com/posts/147686623)**: Microsoft TRELLIS 2 premium app generates top quality 3D models with mesh and texture from images, with libraries precompiled for RTX 1000 to 5000 series GPUs. ([guide](https://furkangozukara.com/apps/trellis-2-app-image-to-3d-mesh-texture-with-unirig-auto-rigging/))
- **[TRELLIS Image to 3D: 1-Click Installers With Multi-Image Input](https://www.patreon.com/posts/117470976)**: TRELLIS V10 turns one image or 2 to 4 views of an object into a textured GLB mesh, a Gaussian splat PLY and an MP4 turntable preview, with low VRAM presets. ([guide](https://furkangozukara.com/apps/trellis-image-to-3d-1-click-installers-with-multi-image-input/))
- **[SAM 3D Objects Gradio App: 1-Click Image to 3D for Windows & Cloud](https://www.patreon.com/posts/144931360)**: Meta SAM 3D Objects Gradio app reconstructs full 3D shape, texture and layout from one image; a 30 MP image takes under 1 minute on RTX 5090. ([guide](https://furkangozukara.com/apps/sam-3d-objects-gradio-app-1-click-image-to-3d-for-windows-cloud/))
- **[Hi3DGen Full Tutorial: Image to 3D Mesh Generation on Windows & Cloud](https://www.patreon.com/posts/130819578)**: Hi3DGen generates detailed 3D meshes from static images, better than TRELLIS and Hunyuan3D-2.0; the tutorial shows install, presets and batch processing. ([guide](https://furkangozukara.com/apps/hi3dgen-full-tutorial-image-to-3d-mesh-generation-on-windows-cloud/))

## ❓ Questions and answers

**Where do I download the Hi3DGen app?**

The installer zip is attached to the [Hi3DGen post on Patreon](https://www.patreon.com/posts/130766890). It downloads about 7 GB of models at the end of the setup.

**Can I use Hi3DGen meshes in Blender or for 3D printing?**

Yes. Open the GLB or OBJ file in Blender, and use the STL file in your slicer.

**Does Hi3DGen create textures?**

No, it creates geometry with UVs. For a mesh with colours and materials use our [TRELLIS 2 app](https://www.patreon.com/posts/147686623).

**What kind of picture gives the best 3D mesh?**

A sharp picture of one object. The tutorial recommends upscaling small pictures to about 1024 pixels first.

## 🔗 SECourses links

[Patreon](https://www.patreon.com/c/SECourses) · [furkangozukara.com](https://furkangozukara.com/) · [YouTube](https://www.youtube.com/@SECourses) · [Discord](https://discord.com/servers/software-engineering-courses-secourses-772774097734074388) · [Stable Diffusion and generative AI hub](https://github.com/FurkanGozukara/Stable-Diffusion) · [About Dr. Furkan Gözükara](https://furkangozukara.com/about/)

---

<!-- SECOURSES:END -->

# This repo is only for SECourses Patreon supporters you are not allowed to use

# Hi3DGen: Bridging the Gap Between 2D Images and High-Fidelity 3D Models
-
## Tutorial Link : https://youtu.be/HjbD20B2C1g
-

### [**Hi3DGen Full Tutorial With Ultra Advanced App to Generate the Very Best 3D Meshes from Static Images**](https://youtu.be/HjbD20B2C1g)

[![image](https://cdn-uploads.huggingface.co/production/uploads/6345bd89fe134dfd7a0dba40/EzyVg24MA6gwEObcXG4yj.png)](https://youtu.be/HjbD20B2C1g)

![1](https://github.com/user-attachments/assets/a42e4004-de30-4639-8c6c-d274a93d9a99)

![2](https://github.com/user-attachments/assets/62b9a395-e0ff-4922-a1b9-86f3659133de)

![3](https://github.com/user-attachments/assets/87433de9-f43d-4d97-becd-14e67a12c370)

![7](https://github.com/user-attachments/assets/10683c17-0828-43e0-a02e-60d7f6b598d9)

![4](https://github.com/user-attachments/assets/e6ed6b58-1d60-42e0-bbc2-8b418882969e)

![5](https://github.com/user-attachments/assets/8bfea15b-5935-4762-9f07-a2656fcefaa9)

![6](https://github.com/user-attachments/assets/95c31fd3-1523-4953-a661-aace3ee1cdc9)


Hi3DGen is the newest state of the art image to 3D mesh generation model. In this tutorial I will show you step by step how to install and use this amazing open source AI model to generate the very best 3D meshes from static images and use in your projects.

## What is new in V19

**Stack:** Python 3.12, CUDA 13, torch 2.13, Gradio 6.30, transformers 5, diffusers 0.41, numpy 2.5. One `requirements.txt` does the whole installation. StableNormal and BiRefNet ship with the app (`third_party/StableNormal`, `hi3dgen/third_party/birefnet`): they no longer depend on remote code, other repositories or the network, and all models are downloaded once by the installer.

**Interface:** colored buttons and a light/dark switch like the other SECourses apps; a live status card with progress, the seed that was used and the timing of every stage; the normal map appears as soon as it exists and the 3D mesh is shown while the UV unwrapping is still running; **Cancel works for a single image, several views and batch** (also in the middle of the UV unwrapping); the display mode and the download format follow what you choose; Performance section with the model memory mode, a *Free GPU memory* button and the number of meshes a batch unwraps at the same time.

**Speed:** the models stay on the GPU between generations when the card has 20 GB or more (*Performance → Model memory*: auto / keep / offload), StableNormal is loaded once instead of for every image, and decimation and UV unwrapping run in a worker process. That keeps the page responsive during the minute they take and lets a batch work on the next image on the GPU while the previous meshes are unwrapped: a batch is two to three times faster, with the same results.

**Same results as V17:** the background masks are pixel identical, the normal maps match at 63 dB PSNR, the meshes agree to within 0.2 % of the model size (the generation is not bit exact between library versions), and the CPU stages (decimation, UV unwrapping, exports) produce identical meshes. `python tools/self_check.py` checks the whole installation, `python tools/golden_check.py run --out runs/x` runs the real pipeline on example images and `compare` checks two result folders.

**Settings for experts:** environment variables `HI3DGEN_MODEL_MEMORY` (auto/keep/offload), `HI3DGEN_MESH_JOBS` (meshes unwrapped at the same time in a batch), `HI3DGEN_MESH_SUBPROCESS=0` (run the mesh steps inside the app again) and `SPCONV_ALGO` (default `native`). Command line: `python secourses_app.py --port 7861 --no-browser --share --model-memory keep`.

## Video Chapters

- 0:00 Introducing Hi3DGen: State-of-the-Art Image-to-3D Model
- 0:34 Advanced Gradio App Features & One-Click Installation
- 1:17 In-Depth App UI Features: Presets & 3D Result Analysis
- 2:14 How to Download & Install Hi3DGen App on Windows
- 2:55 Starting the Fully Automatic Windows Installation Process
- 3:38 Pro Tip: Upscale Input Images with SUPIR for Best Quality
- 4:25 App Parameter Guide and Batch Processing Folder Setup
- 5:12 How to Install and Use on Cloud GPUs (RunPod & Massed Compute)
- 5:46 Installation Complete & How to Resume Failed Model Downloads
- 6:11 Starting The App & Running Your First 3D Generation
- 6:54 Understanding the Generation Process & The Slow xatlas Step
- 8:04 Analyzing The First Generated 3D Mesh in The UI
- 8:26 Locating & Checking The Automatically Saved 3D Files (OBJ, GLB, STL)
- 8:54 How to Set Up & Start Batch Processing Multiple Images
- 9:39 Monitoring Batch Progress & Using The Cancel Feature
- 10:15 Detailed Step-by-Step Guide for RunPod Installation
- 10:55 Detailed Step-by-Step Guide for Massed Compute Installation
- 11:41 Teaser: Ultimate Video Upscaling App Coming Soon

🔗Follow below link to download the zip file that contains App installer - the one used in the tutorial ⤵️
▶️ https://www.patreon.com/posts/The-App-Installer-130766890

🔗 Requirements - Python, Git, CUDA, C++, FFMPEG, MSVC installation tutorial ⤵️
▶️ https://youtu.be/DrhUHnYfwC0

🔗 SECourses Official Discord 10500+ Members ⤵️
▶️ https://discord.com/servers/software-engineering-courses-secourses-772774097734074388

🔗 Stable Diffusion, FLUX, Generative AI Tutorials and Resources GitHub ⤵️
▶️ https://github.com/FurkanGozukara/Stable-Diffusion

🔗 SECourses Official Reddit - Stay Subscribed To Learn All The News and More ⤵️
▶️ https://www.reddit.com/r/SECourses/

🔗 SUPIR Image Upscaling App Tutorial for Upscaling Images With Really Adding New Details ⤵️
▶️ https://youtu.be/OYxVEvDf284

The quest to automatically generate detailed 3D models from a single 2D image is a cornerstone of modern computer vision and graphics. While recent advancements have shown promise, they often fall short, producing models that lack the fine-grained geometric details present in the source image. A new paper from researchers at The Chinese University of Hong Kong, ByteDance, and Tsinghua University introduces **Hi3DGen**, a groundbreaking framework that sets a new standard for high-fidelity 3D generation by cleverly using normal maps as an intermediate "bridge."

The core problem is that directly mapping the pixels of an RGB image to a complex 3D shape is an incredibly difficult task. The process is plagued by ambiguity (how does lighting and texture translate to shape?) and a significant domain gap between clean, synthetic training data and messy, real-world images. Hi3DGen tackles this by breaking the problem into more manageable steps, resulting in stunningly detailed 3D assets that far surpass previous state-of-the-art methods.


> *As seen in the paper's teaser image, Hi3DGen (e) produces a 3D model with significantly richer geometric detail compared to other leading methods, faithfully capturing the intricate patterns of the input image.*

## The Core Innovation: Normal Bridging

Instead of a direct leap from 2D to 3D, Hi3DGen introduces an intermediate step: generating a **normal map**. A normal map is a 2.5D representation that doesn't describe depth, but rather the orientation (the "normal") of the surface at every point. It essentially acts as a detailed geometric blueprint.

This "normal bridging" approach offers two key advantages:
1.  **Reduces Ambiguity:** Normal maps separate geometric shape from texture and lighting information, providing a much clearer and more direct signal for 3D geometry generation.
2.  **Closes the Domain Gap:** It's easier to train a model to predict a normal map from a real-world image than it is to predict a full 3D shape. This intermediate representation acts as a universal translator between varied 2D image styles and the 3D geometry space.

## The Three Pillars of Hi3DGen

The Hi3DGen framework is built on three powerful, interconnected components that work in concert to achieve its remarkable results.


> *The complete Hi3DGen pipeline, showcasing the three core components: the Image-to-Normal Estimator (NiRNE), the Normal-to-Geometry generator (NoRLD), and the DetailVerse data synthesis pipeline.*

### 1. NiRNE: A Superior Image-to-Normal Estimator

The first challenge is to create a high-quality normal map from the input image. This is the job of the **Noise-injected Regressive Normal Estimator (NiRNE)**. NiRNE is designed to produce normal maps that are not only stable and accurate but also exceptionally sharp. It achieves this through a novel architecture:

*   **Noise Injection:** Inspired by the success of diffusion models, NiRNE injects noise into the image features. The paper's analysis reveals that this technique forces the model to pay closer attention to high-frequency information (edges, crevices, and fine patterns), which is precisely where sharp details reside.
*   **Dual-Stream Architecture:** To avoid losing the overall shape while focusing on details, NiRNE uses two parallel processing streams. A "clean stream" processes the original image to understand the low-frequency, coarse structure, while a "noisy stream" focuses on capturing the high-frequency details. This "divide and conquer" strategy ensures both robustness and sharpness.
*   **Domain-Specific Training:** NiRNE is trained smartly. It uses real-world data (which is great for generalizability but often has noisy labels) to train the clean stream for overall shape. It then uses pristine, high-quality synthetic data to fine-tune the noisy stream, allowing it to learn to add sharp, accurate details as a "residual" on top of the coarse structure.

### 2. NoRLD: From Normal Map to 3D Geometry

Once NiRNE produces a high-quality normal map, the **Normal-Regularized Latent Diffusion (NoRLD)** model takes over. This component is responsible for synthesizing the final 3D geometry, conditioned on the detailed blueprint provided by the normal map.

While other methods might use a normal map simply as an initial input, NoRLD goes a step further. It employs **online normal regularization**. During the diffusion process—where a 3D shape is gradually formed from noise—NoRLD constantly checks its work. At each step, it renders the normal map of the partially-generated 3D shape and compares it to the target normal map from NiRNE. The difference is used as an additional loss signal to guide the generation.

> This is a crucial distinction: NoRLD doesn't just start with the right instructions; it continuously references the blueprint throughout the entire construction process, ensuring the final 3D model is highly consistent with the geometric details of the input normal map.

### 3. DetailVerse: The Fuel for High-Fidelity

High-quality models require high-quality data. The researchers found that existing 3D datasets like Objaverse, while large, are dominated by objects with simple geometry and plain surfaces. Training on such data inherently limits a model's ability to generate complex details.

To solve this, they built **DetailVerse**, a massive synthetic dataset of **700,000 high-quality 3D assets** specifically designed to be rich in geometric complexity. The creation pipeline is a feat of engineering in itself:
1.  **Text Prompt Curation:** Starting with 14 million text prompts, they used LLMs to filter, classify, and standardize them to describe diverse, single-objects with clear geometric attributes.
2.  **High-Quality Image Generation:** The state-of-the-art text-to-image model `Flux.1-Dev` was used to generate images from these prompts, with specific instructions for isometric views and high detail.
3.  **Robust 3D Synthesis:** The powerful image-to-3D model `Trellis` was used to convert these images into 3D meshes.
4.  **Rigorous Quality Control:** The resulting 3D assets underwent a strict filtering process, using both automated checks (a DINOv2-based quality classifier) and human expert evaluation to ensure only the highest-quality, artifact-free models made it into the final DetailVerse dataset.

As shown in the paper's statistics, the average number of "sharp edges" in a DetailVerse model is **45,773**, an order of magnitude higher than in datasets like Objaverse-XL (1,119). This data provides the essential "fuel" for training Hi3DGen to understand and reproduce intricate geometry.

## Results: Setting a New State of the Art

Hi3DGen's performance was rigorously evaluated, and the results speak for themselves.

*   **Qualitative Superiority:** As seen in numerous visual comparisons, Hi3DGen consistently generates 3D models with superior detail and fidelity to the input image. It excels at capturing complex textures, sharp edges, and subtle surface variations that other models miss entirely.
*   **Quantitative Dominance:** In quantitative benchmarks for normal estimation, NiRNE significantly outperforms both regression-based and diffusion-based methods on key metrics like Normal Error (NE) and Sharp Normal Error (SNE).
*   **User-Approved:** In a user study involving both amateur 3D users and professional 3D artists, Hi3DGen's results were overwhelmingly preferred over five other leading models, including Hunyuan3D-2.0, Dora, Clay, Tripo-2.5, and Trellis.


> *Hi3DGen (in purple) was the top choice for both professional artists and amateur users, demonstrating its superior generation quality.*

## Conclusion and Significance

Hi3DGen represents a significant leap forward in single-image 3D generation. By rejecting the direct 2D-to-3D approach and instead adopting a "normal bridging" strategy, the framework effectively decomposes a complex problem into solvable parts. The combination of a specialized normal estimator (NiRNE), a regularized geometry generator (NoRLD), and a purpose-built, detail-rich dataset (DetailVerse) creates a synergistic system that achieves unprecedented fidelity.

This work not only sets a new benchmark for performance but also provides a powerful new direction for future research, paving the way for applications in gaming, virtual reality, digital art, and e-commerce where high-quality 3D assets can be generated from simple photographs with ease.

![7](https://github.com/user-attachments/assets/9da7122a-de30-42aa-8dcc-45df97827d36)
![6](https://github.com/user-attachments/assets/e609df56-776e-4020-a967-d16d54b7deb8)
![5](https://github.com/user-attachments/assets/b829a34e-46a0-4d80-bf5d-e06493cc6186)
![4](https://github.com/user-attachments/assets/3a095b21-9569-4b71-9db4-173689db027d)
![3](https://github.com/user-attachments/assets/407565e5-e78c-4adb-ad2e-d45c911091f1)
![2](https://github.com/user-attachments/assets/e367d92d-b1ec-4c30-bd21-4472f974bac0)
![1](https://github.com/user-attachments/assets/7cef3dca-054f-4914-9cc4-1c45496a0b34)


