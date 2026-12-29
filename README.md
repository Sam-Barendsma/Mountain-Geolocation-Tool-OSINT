# Mountain Geo-location Tool

![Results](docs/2.png)

> [!TIP]
> **Disclaimer and backstory**:
> I made this tool after working on some Bellingcat challenges, it started as a hobby project 100% my own code and creativity. After ~3 weeks I got actually good results on simple pictures but reached what I myself could achieve (with my current knowledge and free time) so I thought of leaving it at that. Then Bellingcat came with the December challenges where there are multiple mountain range pictures so my curiosity got spooled up again. I knew I could not finish this further since I am not a coding God and have a life :) so I turned to AI. Here is the disclaimer part, I used AI to essentially totally rewrite my idea and project and expand on it. Especially the webui is 100% AI. Without it this would not exist and I want to be clear that I do not take credit for this project as my own. It has gone trough a lot of manual testing and code reviews by me so I get the gist of what it did.
 
> [!IMPORTANT]
> **Requirements: Min | Recommended | Fast**
> using the recommended set will get you a ~5 minute scan per picture given that you have a average area set. For the first runs it will be slower than usual (~25 minutes) because there is no cached DEM map available. Scaling cpu and memory will not make the first runs faster because the bottleneck is the connection speed. Scaling cpu and mem will however make the processing faster.
> - Environment: Tested on Vmware 
> - OS: Linux (tested on Kali and Trace Labs OS)
> - Storage: 5GB | 10GB (for caching which can be adjusted)
> - Memory: 4GB | 8GB
> - CPU: 1 processor 2 cores (2 Vcores) | 1 processor 4 cores (4 Vcores) | 1 processor 8 cores (8 Vcores)
> - VPN: none or PAID. (watch out for free slow vpn's , a DEM map can get quite large and aa free VPN is a lot of the time very slow)


## The Tool:
Mountain OSINT allows a single mountain photo to be used as a geolocation foothold. It is meant for beginners and experts with clear explanations and descriptions at every step. You can use the webui or the terminal version, both work fine but the webui is much more clear and IMO the best way to use it. The tool still has some fine tuning to do so please make feature or issue posts if you think of one. The tool uses a truck load of clever tricks (some of which mine and some very cool ones from the agent) here is a short list: 
- EXIF data if available (FOV, brand, model, etc) where you can opt in to use the data for a better result.
- It uses Rayleigh scattering (which is f-ing awesome) to guess depth in overlapping ridges.
- There are loads of filter options to narrow the search area.
- Scoring confidence using a combination of Ncc and Dncc


## Installing and starting:
Install:
```bash
git clone https://github.com/Sam-Barendsma/Mountain-Geolocation-Tool-OSINT
cd Mountain-Geolocation-Tool-OSINT
bash install.sh
```
**What `install.sh` does:**
It creates an isolated local Python virtual environment (venv) inside the project folder it installs the required Python dependencies there (without touching your system Python), and links the `mountain-osint` and `mountain-osint-lite` commands so you can launch them from any terminal. It does not install background services or send any telemetry.

Start WebUI:
```bash
mountain-osint
```
it will tell you the ip:8080 (default 127.0.0.1:8080)

Start terminal:
```bash
mountain-osint-lite
```

## Getting the best results:
Using the filters correctly is very important, read all the descriptions and if you are not sure click both options or “any”. Its not a magic tool so don’t expect the exact point when you upload a image draw bad lines, don’t fill in filters correctly and select 800.000km2 of area to scan. Selecting a area under 100.000km2 is recommended but not essential. knowing a general area is extremely useful. the build in filters for selecting mountain ranges only includes 156 areas. it is best practice to use the manual box selectin if you know the general area. sometimes its faster to fid the general area yourself with the help of the environment and use that to for example filter for only the French part of the alps. 


## OPSEC:
none of your data will be uploaded anywhere. The tool only needs internet for downloading the DEM maps and OpenStreetMap access. and even the DEM maps will be cached so it does not need to download them again. Gmaps and Peakfinder links are passive and don’t trigger anything unless you explicitly click them.

> [!NOTE]
> **Additional information:**
> AI model used: Gemini Neon (High thinking)

## License & Data Attribution
This project is licensed under the **MIT License** see the [LICENSE](LICENSE) file for details.

## Attachments:
![Results](docs/1.png)
![Results](docs/2.png)
![Results](docs/3.png)
![Results](docs/4.png)
