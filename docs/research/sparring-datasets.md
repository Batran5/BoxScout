# Boxing sparring video datasets for M1 tracking and the evaluation set

**Date:** 2026-12-03
**Scope:** Public video of two people boxing each other, for testing BoxScout's YOLOX + ByteTrack + RTMPose pipeline (M1: stable track IDs for both boxers through clinches and crossings) and, later, a punch-labelled evaluation set split by boxer.
**Method:** I checked primary sources only: paper pages and data-availability sections, repositories, data hosts, and the Wikimedia Commons, Internet Archive and Hugging Face APIs. I downloaded no dataset or video files. I fetched only metadata, file listings and Commons poster-frame thumbnails, to check what the clips show. I created no accounts.

## Summary

**Nothing found meets all four hard requirements with every point verified.** The two gaps that recur are an unstated age for participants and a missing licence for the footage. The best-annotated real boxing set is BoxingWeb (BoxMind, arXiv 2601.11492): two boxers per clip, coach-labelled punches with hand and timing, and an openly downloadable 5.19 GB archive. It is rejected because the repository has no licence, despite its README pointing to a LICENSE file, and because it is broadcast footage at 30 fps with shot cuts.

**Top recommendation for M1: the MMA sequences of Harmony4D (NeurIPS 2024).**
- **Why:** It is the only candidate that is openly downloadable without an account and has a stated permissive licence (`license: mit` on the Hugging Face dataset card). It shows two people in close-contact combat from many stationary multi-view cameras. It ships ground-truth 2D bounding boxes, track IDs and 2D/3D poses, so we can score ByteTrack ID switches through clinches directly.
- **What it lacks:**
  - It is MMA (striking plus grappling), not boxing.
  - Participant ages are not stated. Treat it as "age unverified" until the authors confirm.
  - The released frames appear to be processed at 20 fps, although the capture was 60 fps.
  - It has no per-punch labels.
- **Size:** The smallest MMA archive is 2.34 GB (`test/15_mma4.zip`). All six MMA archives total about 67 GB.

**Quick boxing-specific smoke test:** a public-domain U.S. Army clip on Wikimedia Commons of a real adult-division bout (60 s, 1080p). It is an edited news package with cuts, so it can only sanity-check the detector and tracker, not M1 stability.

**Evaluation set:** no public dataset gives adult, licensed, fixed-camera sparring with per-punch, per-boxer, left/right labels. Our own recordings, or emailing the BoxMind authors about BoxingStudio, look like the only realistic paths.

## Ranked viable candidates (closest first; none passes every hard requirement cleanly)

| # | Name | Link | Two-person? | Adults? | Camera / fps | Annotations | Licence | Access steps | Size |
|---|---|---|---|---|---|---|---|---|---|
| 1 | Harmony4D: MMA (and Karate) sequences | https://huggingface.co/datasets/Jyun-Ting/Harmony4D | Yes, 2 subjects per sequence, close contact. MMA, not boxing | **Age unverified** (24 subjects, IRB consent, ages not stated) | 20+ stationary GoPro exo views plus optional Aria ego views. Captured at 4K/60 fps, processed at 20 fps | 2D bboxes, track IDs, 2D and 3D pose, SMPL meshes, contact. No punch labels | `mit` (HF card licence field). Code repository also MIT | Direct download from HF. No account, not gated | MMA: 2.34 GB (smallest zip) to about 67 GB (all 6 MMA zips). Whole dataset 352 GB |
| 2 | USAG Bavaria Halloween Boxing Championship 2026 (AFN Bavaria) | https://commons.wikimedia.org/wiki/File:AFN_Bavaria_-_Get_Fit-_USAG_Bavaria_Hosts_2026_Halloween_Boxing_Championship_(1029202).webm | Yes, a real bout in a ring | Very likely (active-duty and reserve service members). **Individual ages not stated** | Edited news package: handheld, cuts. 1920x1080, 60 s. fps not listed | None | Public domain (U.S. Army work) | Direct download from Commons. No account | 24.2 MB |
| 3 | All American Week 2025 Boxing and Combatives (120fps) B-roll, DVIDS | https://www.dvidshub.net/video/963592/all-american-week-2025-boxing-and-combatives-120fps | Yes, boxing semifinals and finals | Very likely (82nd Airborne paratroopers). **Individual ages not stated** | B-roll. **120 fps** per the title. Camera style not stated. 11:43 long | None | Public domain, subject to the DVIDS copyright page | **Needs a free DVIDS account** ("Register/Login to Download") | Not listed |
| 4 | Savate partner pad work: Thierry Gilletto and Axelle Clerc-Berthilier (2 clips) | https://commons.wikimedia.org/wiki/File:Thierry_Gilletto_et_Axelle_Clerc_Berthilier_%C3%A0_l%27entra%C3%AEnement_-_2.webm | Yes, coach holding pads, athlete striking (partner drill). Savate, so kicks too | **Age unverified** (coach is clearly adult. Athlete's birth date is not on Wikidata) | Wide shot of the whole ring from ringside, iPhone XS. 1920x1080. fps not listed (likely 30) | None | CC0 | Direct download from Commons | 15.2 MB + 38.8 MB (about 73 s total) |
| 5 | Melania Sorroche vs Mayerlin Rivas, WBA world title (full fight) | https://commons.wikimedia.org/wiki/File:Melania_v_Mayerlin_Campeonato_Mundo_AMB_TV_tves.webm | Yes, full professional bout | Professional world-title fight. **Ages not stated on the page** | TV broadcast with cuts and zooms. 400x242, 51.5 min | None | Public domain ("PD Venezuela official", TVeS) | Direct download from Commons | 164.8 MB |
| 6 | "Mono vs Alex" Muay Thai fight, Koh Samui | https://archive.org/details/RoyMonovsAlexMonovsAlexWMV_1 | Yes, a fight between two camps | **Age unverified** | 320x240 WMV, 6.6 min. Camera not described | None | CC BY-NC-SA 2.5 | Direct download from Internet Archive | 17.6 MB |

## Candidate details

### 1. Harmony4D: MMA and Karate sequences

- **What it is:** A NeurIPS 2024 dataset of close human-to-human interaction (hugging, grappling, fencing, dancing, karate, MMA) captured with a multi-view rig. https://jyuntins.github.io/harmony4d/
- **Scale:** 208 video sequences, 24 unique subjects, 1.66M images, 3.32M human instances, more than 20 synchronised cameras. https://github.com/jyuntins/harmony4d
- **Cameras:** The exo views are 20+ GoPros, and the optional Meta Aria glasses are "aligned to the stationary cameras". The rig is "portable and can be moved across locations", so cameras are fixed during a capture. https://arxiv.org/html/2410.20294
- **Frame rate and resolution:** Recorded at 60 fps and 4K (3840x2160), with clips processed at 20 fps. The released frames are probably at 20 fps, which I did not verify by listing an archive. https://arxiv.org/html/2410.20294
- **Annotations:** Camera parameters, 2D bounding boxes, human tracking IDs, 2D and 3D poses, SMPL meshes, and vertex-level contact. https://arxiv.org/html/2410.20294
  - The track-ID ground truth matters most for us: we can measure ID switches through clinches directly instead of eyeballing them.
- **Two people:** "24 unique subjects, two per sequence." https://arxiv.org/html/2410.20294
- **Age:** Not stated. Participants "provided informed consent following IRB guidelines". https://arxiv.org/html/2410.20294 **Status: age unverified.**
- **Licence:**
  - The Hugging Face dataset API reports `"cardData":{"license":"mit"}` and the tag `license:mit`, with `"gated":false`. https://huggingface.co/api/datasets/Jyun-Ting/Harmony4D
  - The dataset README itself is empty (24 bytes). https://huggingface.co/datasets/Jyun-Ting/Harmony4D
  - The code repository is MIT, per the GitHub licence API. https://github.com/jyuntins/harmony4d/blob/main/LICENSE
  - The project website footer is CC BY-SA 4.0, but that covers the site, not the data. https://jyuntins.github.io/harmony4d/
- **Access:** Direct Hugging Face download, then unzip into `data/train/...` and `data/test/...`. https://github.com/jyuntins/harmony4d/blob/main/assets/DOWNLOAD.md
- **File sizes:** From the HF tree API, https://huggingface.co/api/datasets/Jyun-Ting/Harmony4D/tree/main/train and https://huggingface.co/api/datasets/Jyun-Ting/Harmony4D/tree/main/test

  | Group | Archives | Total |
  |---|---|---|
  | MMA | test/15_mma4.zip 2.34 GB, test/16_mma5.zip 11.07 GB, train/12_mma.zip 17.43 GB, train/13_mma2.zip 14.85 GB, train/14_mma3.zip 10.68 GB, train/15_mma4.zip 10.65 GB | about 67 GB |
  | Karate | train/09_karate.zip 12.69 GB, train/10_karate2.zip 13.31 GB, train/11_karate3.zip 13.73 GB | about 39.7 GB |
  | Whole dataset | | "352 GB" (HF page) |

- **Fit for M1:**
  - **Good:** Two people in sustained close contact, static cameras, many viewpoints (we can pick the most side-on one), and ground-truth boxes and IDs.
  - **Bad:** It is MMA, not boxing, so stance, gloves and clinch behaviour differ. It runs at 20 fps. Its frames are very high resolution, so it will be slow on CPU.
  - **Recommendation:** Start with `test/15_mma4.zip` (2.34 GB).
- **Fit for the evaluation set:** None, because it has no punch labels.

### 2. USAG Bavaria Halloween Boxing Championship 2026 (Wikimedia Commons)

- **Description:** "U.S. Army Soldiers and military personnel compete in the U.S. Army Garrison Bavaria Halloween Boxing Championship ... Grafenwoehr, Germany, Oct. 31, 2026 ... active-duty and reserve service members." https://commons.wikimedia.org/wiki/File:AFN_Bavaria_-_Get_Fit-_USAG_Bavaria_Hosts_2026_Halloween_Boxing_Championship_(1029202).webm
- **Format:** 1920x1080, 60.06 s, 24.2 MB. Credit "U.S. Army video by Staff Sgt. Jamie Robinson". Licence "Public domain". (Same page; values from the Commons API.)
- **Content check:** The poster frame shows two headguarded boxers in a ring, shot from ringside. It is a produced "Get Fit" segment, so expect cuts and camera moves. **Not suitable for an M1 sign-off.** Useful as a licence-clean smoke test.
- **Age:** Service members. U.S. enlistment is possible at 17 with parental consent, so adult status is very likely but not individually verified.

### 3. DVIDS: All American Week 2025 Boxing and Combatives (120fps)

- **Description:** "U.S. Army Paratroopers from the 82nd Airborne Division box in the ring during the All American Week boxing and combatives tournaments at Fort Bragg ... May 21, 2025." https://www.dvidshub.net/video/963592/all-american-week-2025-boxing-and-combatives-120fps
- **Content:** Category B-Roll, 11:43 long. Shot list: 0:00 Boxing Semifinals, 6:30 Boxing Finals, 8:32 Combatives Finals. 120 fps per the title. (Same page.)
- **Licence:** Marked "Public Domain", "must comply with the restrictions shown on" https://www.dvidshub.net/about/copyright. (Same page.)
- **Access:** "Register/Login to Download". Somebody on the team would have to create a free DVIDS account. I did not.
- **Why it ranks here:** B-roll is often longer, less-cut takes than a news package, and 120 fps beats our preference. Camera stability is unverified.
- **More like it:** DVIDS likely holds more military boxing B-roll ("smoker", "fight night", "Rumble in the Deid"), for example https://www.dvidshub.net/video/955484/airmen-trains-rumble-deid-iv. That particular video is training footage, not a bout.

### 4. Savate partner pad work (Wikimedia Commons, CC0)

- **Files:**
  - https://commons.wikimedia.org/wiki/File:Thierry_Gilletto_et_Axelle_Clerc_Berthilier_%C3%A0_l%27entra%C3%AEnement_-_1.webm (19.8 s, 15.2 MB)
  - https://commons.wikimedia.org/wiki/File:Thierry_Gilletto_et_Axelle_Clerc_Berthilier_%C3%A0_l%27entra%C3%AEnement_-_2.webm (52.9 s, 38.8 MB)
  - Both are 1920x1080, licence CC0, by Benoît Prieur, 2019-08-29, "Videos taken with iPhone XS".
- **Content check:** Poster frames show a wide shot of a whole ring from just outside the ropes, with a coach holding pads and an athlete kicking and punching. This is partner drill work, which our requirement allows. The ropes cross the bodies, which is a realistic occlusion test.
- **Age:** The athlete's Wikidata item has no birth date (https://www.wikidata.org/wiki/Q66894005), and the same club appears in youth-event uploads. **Age unverified. Do not use until confirmed.**

### 5. Melania Sorroche vs Mayerlin Rivas, WBA title fight (Wikimedia Commons)

- **Details:** Full fight ("Combate Completo"), 51.5 min, 400x242, 164.8 MB, licence "Public domain" under "PD Venezuela official", source TVeS. https://commons.wikimedia.org/wiki/File:Melania_v_Mayerlin_Campeonato_Mundo_AMB_TV_tves.webm
- **Fit:** Long and continuous, with two boxers and real clinches, but broadcast cuts and zooms at very low resolution. Pros are almost certainly adults, but the page does not state ages.

### 6. "Mono vs Alex" Muay Thai (Internet Archive)

- **Details:** "A nice muay thai fight between two camps here on Samui." 320x240 WMV, 394.7 s, 17.6 MB, licence http://creativecommons.org/licenses/by-nc-sa/2.5/. https://archive.org/details/RoyMonovsAlexMonovsAlexWMV_1 (values from https://archive.org/metadata/RoyMonovsAlexMonovsAlexWMV_1)
- **Fit:** Licence OK for non-commercial use, but ages are not stated and the resolution is very low. Last resort.

## Rejected

| Dataset / file | Link | Reason |
|---|---|---|
| BoxingWeb (BoxMind, arXiv 2601.11492) | https://github.com/gouba2333/BoxingWeb, data at https://cloud.tsinghua.edu.cn/d/c435311fecda4566ae76/ (single file `boxingweb.rar`, 5,190,972,710 bytes, listed through the Seafile share API) | **No licence.** The README says "refer to the LICENSE file" but the repository has no LICENSE file (GitHub API `license: null`). The footage is collected from "public broadcast sources (e.g., YouTube)", at 30 fps with "frequent shot transitions" (https://arxiv.org/html/2601.11492v2). Ages are not stated. Otherwise strong: two boxers (red and blue corner), coach-labelled punch start and end times with the hand used, and first-frame corner annotations for tracking. **Worth emailing the authors about licence terms.** |
| BoxingStudio (BoxMind, arXiv 2601.11492) | https://arxiv.org/html/2601.11492v2 | Not released as far as I can verify. The paper describes 30 sparring rounds with the National Team, 4 synchronised views at 60 fps and 1080p, coach punch labels with hand, and 3D keypoints. Ideal on paper, but the only Tsinghua share holds `boxingweb.rar`. Ages and licence are not stated. |
| BoxMAC (arXiv 2412.18204) | https://arxiv.org/abs/2412.18204 | The paper is withdrawn, and neither it nor v1 has a data link or licence (https://arxiv.org/html/2412.18204v1). 4 PTZ cameras, 25 fps, faces blurred. |
| PhysPose elite-boxer sparring (arXiv 2504.08175) | https://hosseinfeiz.github.io/physpose/ | The dataset is listed as "Coming Soon". No licence, and camera, fps and ages are not stated. |
| Inspire Institute top-view boxing data (arXiv 2311.11471) | https://arxiv.org/abs/2311.11471 | Private training data (10 h 21 min, 45 athletes, 189 bouts, overhead camera at 70 fps). There is no data-availability statement or release, and ages are not stated. |
| FACTS boxing subset (arXiv 2412.16454) | https://arxiv.org/html/2412.16454v1 | Built from the Stefański Olympic Boxing Kaggle footage of the 2021 Szczyrk league, the same youth league already rejected. |
| NealBeans/BoxingDataset (HF) | https://huggingface.co/datasets/NealBeans/BoxingDataset | A derivative of the same youth-league Kaggle set. Licence "other", non-commercial. |
| Olympic Boxing Punch Classification (Kaggle, piotrstefaskiue) | https://www.kaggle.com/datasets/piotrstefaskiue/olympic-boxing-punch-classification-video-dataset | Already rejected (youth league). The paper confirms "Silesian league for junior, cadet and senior boxers", 4 GoPro Hero8 cameras at 50 fps (https://pmc.ncbi.nlm.nih.gov/articles/PMC11353713). |
| Boxing jab skeleton dataset (Kaggle, denuwang) | n/a | Already rejected (stick-figure PNGs). |
| BoxingVI (arXiv 2511.16524) | https://github.com/Bikudebug/BoxingVI | Already rejected. Rechecked: still no licence. The repository contains only `Figure/` and `README.md`, with data on Google Drive. |
| MMA Fighter Pose Estimation (Mendeley) | https://data.mendeley.com/datasets/c456bnk8bm/2 | Still images (5,109 frames from UFC broadcasts), not video. Keypoints are model-generated (YOLOv11x-pose). CC BY-NC-SA 4.0. |
| Reactive motion from boxing matches (arXiv 2604.22164) | https://arxiv.org/abs/2604.22164 | No data release or licence stated. |
| CHI3D / FlickrCI3D | https://ci3d.imar.ro/download | Lab mocap interactions, not boxing. Login required, and I could not read the licence (/legal). |
| Hi4D | https://yifeiyin04.github.io/Hi4D/ | Studio close interactions, no boxing stated. Needs an application form. Dataset licence not stated. |
| SportsMOT | https://github.com/MCG-NJU/SportsMOT | Basketball, football and volleyball only (CC BY-NC 4.0). |
| Kinetics-700 "punching person (boxing)" | https://github.com/cvdfoundation/kinetics-dataset | 10 s YouTube clips of mixed content. The CC BY 4.0 licence covers Google's annotations, not the uploaders' footage. Ages unverified, no fixed camera. Class name confirmed in the label map (https://raw.githubusercontent.com/open-mmlab/mmaction2/main/tools/data/kinetics/label_map_k700.txt). |
| Roboflow Universe boxing projects (e.g. https://universe.roboflow.com/techling/boxing-r3kow) | https://universe.roboflow.com/ | Image datasets, not continuous video. Download needs an account. |
| Commons: Boxing in Mitchells Plain | https://commons.wikimedia.org/wiki/File:Boxing_in_Mitchells_Plain.webm | Description says children participate. **Under-18s.** |
| Commons: VIDEO0021 01 | https://commons.wikimedia.org/wiki/File:VIDEO0021_01.webm | Description "kid boxer". **Under-18s.** |
| Commons: Boxer.webm, Boxing training.webm (Evworo) | https://commons.wikimedia.org/wiki/File:Boxer.webm | Single-person shadow boxing (poster frame checked). |
| Commons: SweArena 2026 sparring 01–03 | https://commons.wikimedia.org/wiki/File:SweArena_2026_-_sparring_01.webm | Ludosport (lightsaber) tournament, not boxing. |
| Commons: EK Kickboksen 2023 in de IISPA | https://commons.wikimedia.org/wiki/File:EK_Kickboksen_2023_in_de_IISPA.webm | Says athletes "18 jaar en ouder" (adults, CC BY 3.0), but it is a 640x360 news package of interviews and cuts (poster frame is an interview), and it is tagged "License review needed". |
| Commons: Day of the Town 2017 Kickboxing / Russian boxing clips | https://commons.wikimedia.org/wiki/File:Day_of_the_Town_(2017-09-09)_-_Russian_boxing_-_0025.webm | Handheld close-ups at a street festival (poster frames checked). Ages unverified. |
| Commons: EVD-boxeo-000…005 | https://commons.wikimedia.org/wiki/File:EVD-boxeo-000.ogv | 320x224 technique clips, ages unverified. |
| Commons: Muay Thai in Lamai / Thai boxing in Wat Kungtaphao | https://commons.wikimedia.org/wiki/File:Muay_Thai_in_Lamai.webm | 10 s distant crowd shot / 320x240 temple-fair fight. Ages unverified. |
| Commons: Rumble in the Deid IV clips | https://commons.wikimedia.org/wiki/Category:Rumble_in_the_Deid_IV | Training and introduction footage, not bouts. |
| Commons: Bokswedstrijd (1931) and other newsreels | https://commons.wikimedia.org/wiki/File:Bokswedstrijd.webm | Historic newsreel: cuts, sped-up shots, low frame rate. |
| Internet Archive: First Day of Sparring in Tae Kwon Do | https://archive.org/details/Niotv-FirstDayOfSparringInTaeKwonDo244-2 | A child's first sparring class (likely). **Age unverified. Do not use.** CC BY-NC-ND 3.0. |
| Internet Archive: Ben vs. Weston | https://archive.org/details/MeBenvsWestonbenvswestonMP4 | 352x288, 68 s home video. Ages unverified. |

## Open questions

1. **Harmony4D:**
   - What does the MMA content actually show (striking only, or striking and grappling)?
   - What frame rate and format are released (per-camera JPEGs at 20 fps)?
   - Where are the annotation files?
   - Are all participants adults?
   - I did not list the contents of any zip. The authors (contact through https://github.com/jyuntins/harmony4d) would need to confirm ages before use.
2. **Harmony4D licence:** The `mit` tag is the only dataset-level licence statement, because the dataset card README is empty. MIT is a software licence, so we should confirm with the authors that it is intended for the data.
3. **BoxingWeb / BoxingStudio:** Ask the BoxMind authors (Tsinghua) what licence covers `boxingweb.rar`, and whether BoxingStudio (60 fps, 4-view sparring) can be shared on request. If both answers are yes, BoxingStudio would satisfy nearly every preference, including punch labels with hand.
4. **DVIDS 963592:** Is the camera static, and are bouts continuous? This needs an account to download. Military participants' ages are not individually stated.
5. **Savate clips:** The athlete's age at filming (2019) is unknown.
6. **BoxMAC:** The paper is withdrawn, and I did not contact the author to ask whether the data will be re-released.
7. **Not searched exhaustively:** Papers with Code is now redirected or limited, and I did not use it. I did not open individual Roboflow projects beyond the search listing. IEEE Xplore papers behind paywalls (e.g. the Springer "Real-Time Combat Training Analytics" chapter, https://link.springer.com/chapter/10.1007/978-3-032-08511-5_26) were not checked for data availability.
