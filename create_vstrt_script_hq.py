def create_vstrt_script_hq(self, post_processing_settings, matrix, input_resolution=None):
    
    import pycuda.driver as cuda
    #from vsbasicvsrpp import basicvsrpp
    import logging
    import traceback
    from datetime import datetime
    import unicodedata  # Added this import
    import os
    
    
    
    # Debug logging setup
    process_log_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "process.log")
    print(f"Logging to: {process_log_path}")
    
    # Force logging configuration with encrypted handler
    logging.basicConfig(
        level=logging.DEBUG,
        format='%(asctime)s - %(levelname)s - %(message)s',
        force=True,
        handlers=[
            EncryptedFileHandler(process_log_path, mode='a'),
            logging.StreamHandler()  # Console output remains unencrypted
        ]
    )
    
    logger = logging.getLogger(__name__)
    logger.info("="*50)
    logger.info("Starting VPY script generation")
    
    import pycuda.driver as cuda
    # Initialize CUDA context
    cuda.init()
    device = cuda.Device(0)  # Use device ID 0 or modify if multiple GPUs are available
    cuda_context = device.make_context()
    try:
        if not self.video_width or not self.video_height:
            raise ValueError("Video dimensions (width, height) are not set. Ensure get_video_meta_info() is called.")
        if not self.fps:
            raise ValueError("FPS is not set. Ensure get_video_meta_info() is called.")
        print(f"[INFO] Creating script for {self.video_width}x{self.video_height} at {self.fps:.3f} FPS.")
        logger.info(f"Creating script for {self.video_width}x{self.video_height} at {self.fps:.3f} FPS.")

        #matrix_s = '2020ncl' if self.is_hdr else '709'
        
        # Retrieve metadata and matrix value first
        self.original_width, self.original_height, _, _, self.matrix = self.get_vstrt_matrix_info(self.input_video)

        # Use the detected matrix value instead of hardcoding
        matrix_s = self.matrix  # This replaces the hardcoded line

      
        # At the start of create_vstrt_script
     
                    
        
        fps_num = self.fps_num
        fps_den = self.fps_den

        # Print metadata
        print(f"[INFO] Original resolution: {self.original_width}x{self.original_height}, Format: {self.matrix}")

        # Prepare script output directory
        plugin_dir = Path(resource_path("vapoursynth64")) / "plugins"
        vpy_script_path = plugin_dir / "1.vpy"

        # Plugin paths
        ffms2_path = str(plugin_dir / "ffms2.dll") if os.name == "nt" else str(plugin_dir / "ffms2.so")
        lsmash_path = str(plugin_dir / "LSMASHSource.dll") if os.name == "nt" else str(plugin_dir / "LSMASHSource.so")
        vstrt_path = str(plugin_dir / "vstrt.dll") if os.name == "nt" else str(plugin_dir / "vstrt.so")
        akarin_path = str(plugin_dir / "akarin.dll") if os.name == "nt" else str(plugin_dir / "akarin.so")
        mvtools_path = str(plugin_dir / "libmvtools.dll") if os.name == "nt" else str(plugin_dir / "libmvtools.so")
        misc_path = str(plugin_dir / "miscfilters.dll") if os.name == "nt" else str(plugin_dir / "miscfilters.so")
        knlm_path = str(plugin_dir / "knlmeanscl.dll") if os.name == "nt" else str(plugin_dir / "knlmeanscl.so")
        deblock_path = str(plugin_dir / "Deblock.dll") if os.name == "nt" else str(plugin_dir / "Deblock.so")
        dctfilter_path = str(plugin_dir / "dctfilter.dll") if os.name == "nt" else str(plugin_dir / "dctfilter.so")
        deblockpp7_path = str(plugin_dir / "DeblockPP7.dll") if os.name == "nt" else str(plugin_dir / "DeblockPP7.so")
        edgefixer_path = str(plugin_dir / "EdgeFixer.dll") if os.name == "nt" else str(plugin_dir / "EdgeFixer.so")
        addgrain_path = str(plugin_dir / "addgrain.dll") if os.name == "nt" else str(plugin_dir / "addgrain.so")
        bm3d_path = str(plugin_dir / "bm3d.dll") if os.name == "nt" else str(plugin_dir / "bm3d.so")
        bm3dcuda_path = str(plugin_dir / "bm3dcuda.dll") if os.name == "nt" else str(plugin_dir / "bm3dcuda.so")
        ckn_path = str(plugin_dir / "chickendream.dll") if os.name == "nt" else str(plugin_dir / "chickendream.so")
        placebo_path = str(plugin_dir / "libvs_placebo.dll") if os.name == "nt" else str(plugin_dir / "libvs_placebo.so")
        fft3dfilter_path = str(plugin_dir / "fft3dfilter.dll") if os.name == "nt" else str(plugin_dir / "fft3dfilter.so")
        fmt_path = str(plugin_dir / "fmtconv.dll") if os.name == "nt" else str(plugin_dir / "fmtconv.so")
        tt_path = str(plugin_dir / "ttempsmooth.dll") if os.name == "nt" else str(plugin_dir / "ttempsmooth.so")
        libsvpflow1_path = str(plugin_dir / "libsvpflow1.dll") if os.name == "nt" else str(plugin_dir / "libsvpflow1.so")
        libsvpflow2_path = str(plugin_dir / "libsvpflow2.dll") if os.name == "nt" else str(plugin_dir / "libsvpflow2.so")
        librife_path = str(plugin_dir / "librife_windows_x86-64.dll") if os.name == "nt" else str(plugin_dir / "librife_windows_x86-64.so")
        vmaf_path = str(plugin_dir / "VMAF.dll") if os.name == "nt" else str(plugin_dir / "VMAF.so")
        f3kdb_path = str(plugin_dir / "f3kdb.dll") if os.name == "nt" else str(plugin_dir / "f3kdb.so")
        neo_f3kdb_path = str(plugin_dir / "neo-f3kdb.dll") if os.name == "nt" else str(plugin_dir / "neo-f3kdb.so")
        neo_fft3d_path = str(plugin_dir / "neo-fft3d.dll") if os.name == "nt" else str(plugin_dir / "neo-fft3d.so")
        #VIVTC_path = str(plugin_dir / "VIVTC.dll") if os.name == "nt" else str(plugin_dir / "VIVTC.so")
        tdm_path = str(plugin_dir / "TDeintMod.dll") if os.name == "nt" else str(plugin_dir / "TDeintMod.so")
        dfttest_path = str(plugin_dir / "dfttest.dll") if os.name == "nt" else str(plugin_dir / "dfttest.so")
        bilateral_path = str(plugin_dir / "bilateral.dll") if os.name == "nt" else str(plugin_dir / "bilateral.so")
        nnedi3cl_path = str(plugin_dir / "NNEDI3CL.dll") if os.name == "nt" else str(plugin_dir / "NNEDI3CL.so")
        
        
        #bwdif_path = str(plugin_dir / "bwdif.dll") if os.name == "nt" else str(plugin_dir / "bwdif.so")
        tcanny_path = str(plugin_dir / "tcanny.dll") if os.name == "nt" else str(plugin_dir / "tcanny.so")
        
      
        #libsvpflow1_path = str(plugin_dir / "svpflow1_vs64.dll") if os.name == "nt" else str(plugin_dir / "svpflow1_vs64.so")
        #libsvpflow2_path = str(plugin_dir / "svpflow2_vs64.dll") if os.name == "nt" else str(plugin_dir / "svpflow2_vs64.so")
        
        
        
        #fgrain_path = str(plugin_dir / "fgrain_cuda.dll") if os.name == "nt" else str(plugin_dir / "fgrain_cuda.so")
        nmlcuda_path = str(plugin_dir / "vsnlm_cuda.dll") if os.name == "nt" else str(plugin_dir / "vsnlm_cuda.so")
        # Load VSORT plugin and its dependencies
        vsort_path = str(plugin_dir / "vsort" / "vsort.dll") if os.name == "nt" else str(plugin_dir / "vsort" / "vsort.so")


        rgvs_path = str(plugin_dir / "RemoveGrainVS.dll") if os.name == "nt" else str(plugin_dir / "RemoveGrainVS.so")
        znedi3_path = str(plugin_dir / "libnnedi3.dll") if os.name == "nt" else str(plugin_dir / "libnnedi3.so")
        ctmf_path = str(plugin_dir / "CTMF.dll") if os.name == "nt" else str(plugin_dir / "CTMF.so")
        temp_soften_path = str(plugin_dir / "libtemporalsoften2.dll") if os.name == "nt" else str(plugin_dir / "libtemporalsoften2.so")
        eedi3m_path = str(plugin_dir / "EEDI3m.dll") if os.name == "nt" else str(plugin_dir / "EEDI3m.so")
        tcube_path = str(plugin_dir / "vscube.dll") if os.name == "nt" else str(plugin_dir / "vscube.so")
        imwri_path = str(plugin_dir / "libimwri.dll") if os.name == "nt" else str(plugin_dir / "libimwri.so")
        bestsource_path = str(plugin_dir / "BestSource.dll") if os.name == "nt" else str(plugin_dir / "BestSource.so")


        #tempsmooth_path = str(plugin_dir / "ttempsmooth.dll") if os.name == "nt" else str(plugin_dir / "ttempsmooth.so")

        # Base settings
        blend_value = max(0.0, min(1.0, self.blend_value))
        using_upscale = (self.engine_path is not None) or self.is_cugan
        use_interpolation = self.interpolation_settings is not None
        using_waifu2x = hasattr(self, 'selected_waifu2x_model') and self.selected_waifu2x_model != "Choose SCUNet Model"  # Add this line

        print(f"[DEBUG] is_cugan attribute: {self.is_cugan}")
        print(f"[DEBUG] cugan_model attribute: {self.cugan_model}")
        print(f"[DEBUG] is_cugan value: {self.is_cugan}")
        print(f"[DEBUG] cugan_model value: {self.cugan_model}")

        # Calculate total pixels for UHD detection
        total_pixels = self.video_width * self.video_height
        is_uhd = total_pixels > 2073600  # UHD threshold: 1920x1080 = 2073600

        # Encode the file path to handle special characters
        #encoded_input_video = self.input_video.encode('unicode_escape').decode('utf-8')
       

        script_content = [
            "import vapoursynth as vs",
            "from vapoursynth import core",
            "import havsfunc as haf",  # Add this import

            "core.num_threads = 5",  # Use all available threads
            "core.max_cache_size = 8192",  # Set a reasonable cache size (in MB)
            "from math import ceil, log",
            "from fractions import Fraction",
            "import functools",
            "import vsmlrt",
            "from vsmlrt import Backend, RIFEModel, RIFE, RIFEMerge, CUGAN, Waifu2x, Waifu2xModel, ArtCNN, ArtCNNModel, SCUNet, SCUNetModel",
            "",
            "core = vs.core",
            f"core.std.LoadPlugin(r'{ffms2_path}')",
            f"core.std.LoadPlugin(r'{lsmash_path}')",
            f"core.std.LoadPlugin(r'{vstrt_path}')",
            f"core.std.LoadPlugin(r'{akarin_path}')",
            f"core.std.LoadPlugin(r'{mvtools_path}')",
            f"core.std.LoadPlugin(r'{misc_path}')",
            f"core.std.LoadPlugin(r'{knlm_path}')",
            f"core.std.LoadPlugin(r'{deblock_path}')",
            f"core.std.LoadPlugin(r'{dctfilter_path}')",
            f"core.std.LoadPlugin(r'{deblockpp7_path}')",
            f"core.std.LoadPlugin(r'{edgefixer_path}')",
            f"core.std.LoadPlugin(r'{addgrain_path}')",
            f"core.std.LoadPlugin(r'{bm3d_path}')",
            f"core.std.LoadPlugin(r'{bm3dcuda_path}')",
            f"core.std.LoadPlugin(r'{ckn_path}')",
            f"core.std.LoadPlugin(r'{placebo_path}')",
            f"core.std.LoadPlugin(r'{fft3dfilter_path}')",
            f"core.std.LoadPlugin(r'{vsort_path}')",
            f"core.std.LoadPlugin(r'{libsvpflow1_path}')",
            f"core.std.LoadPlugin(r'{libsvpflow2_path}')",
            #f"core.std.LoadPlugin(r'{fgrain_path}')",
            f"core.std.LoadPlugin(r'{nmlcuda_path}')",
            f"core.std.LoadPlugin(r'{fmt_path}')",
            f"core.std.LoadPlugin(r'{tt_path}')",
            f"core.std.LoadPlugin(r'{librife_path}')",
            f"core.std.LoadPlugin(r'{vmaf_path}')",
            f"core.std.LoadPlugin(r'{f3kdb_path}')",
            f"core.std.LoadPlugin(r'{neo_f3kdb_path}')",
            #f"core.std.LoadPlugin(r'{VIVTC_path}')",
            f"core.std.LoadPlugin(r'{tdm_path}')",
            f"core.std.LoadPlugin(r'{dfttest_path}')",
            f"core.std.LoadPlugin(r'{bilateral_path}')",
            f"core.std.LoadPlugin(r'{nnedi3cl_path}')",
            #f"core.std.LoadPlugin(r'{bwdif_path}')",
            f"core.std.LoadPlugin(r'{tcanny_path}')",
            f"core.std.LoadPlugin(r'{neo_fft3d_path}')",
            #f"core.std.LoadPlugin(r'{mvtools_path}')",  # You already have this
            f"core.std.LoadPlugin(r'{rgvs_path}')",     # Add this for RGVS
            f"core.std.LoadPlugin(r'{znedi3_path}')",   # Add this for ZNEDI3
            f"core.std.LoadPlugin(r'{ctmf_path}')",     # Add this for CTMF
            f"core.std.LoadPlugin(r'{temp_soften_path}')",  # Add this for TempSmooth
            f"core.std.LoadPlugin(r'{eedi3m_path}')",
            f"core.std.LoadPlugin(r'{tcube_path}')",
            f"core.std.LoadPlugin(r'{imwri_path}')",
            f"core.std.LoadPlugin(r'{bestsource_path}')",
                        
            ""
        ]

     

        if hasattr(self, 'engine_path') and self.engine_path:
            using_fp16 = '_fp16' in self.engine_path.lower()
            rgb_format = "vs.RGBH" if using_fp16 else "vs.RGBS"
            print(f"[INFO] Using {'FP16' if using_fp16 else 'FP32'} engine, format: {rgb_format}")
        else:
            using_fp16 = False
            rgb_format = "vs.RGBS"
            print("[INFO] No engine path, defaulting to FP32 format")

        # Determine FP16 or FP32 usage based on engine path
        

        from urllib.parse import quote

        # Then modify your script_content generation:
        ffmpeg_index_folder = resource_path('ffmpeg')  # Get the path using your function
        quoted_index_folder = quote(ffmpeg_index_folder.replace('\\', '/'))

        # Then modify your script_content generation:
        quoted_path = quote(self.input_video.replace('\\', '/'))
        script_content.extend([
            "import os",
            "from urllib.parse import unquote",
            f"source_path = unquote('{quoted_path}')",
            f"ffindex_folder = unquote('{quoted_index_folder}')",  # Pass the pre-computed path
            "ffindex_path = os.path.join(ffindex_folder, os.path.basename(source_path) + '.ffindex')",
            "",
            "os.makedirs(ffindex_folder, exist_ok=True)  # Ensure the directory exists",
            "",
            "clip = core.ffms2.Source(",
            "    source=source_path,",
            "    cachefile=ffindex_path,",  # Store the index in the ffmpeg folder
            "    cache=True,",
            "    seekmode=1,",
            "    threads=0,",
            "    alpha=False",
            ")",
            "# Check if we need to handle missing colorspace info",
            "if not hasattr(clip, 'matrix_s') or clip.get_frame(0).props.get('_Matrix') is None:",
            f"    print('[INFO] No matrix metadata found, applying {matrix_s} matrix')",
            f"    matrix = 1 if '{matrix_s}' == '709' else 9",
            "    clip = clip.std.SetFrameProps(_Matrix=matrix)",
            "    clip = clip.std.SetFrameProps(_Primaries=matrix)",
            f"    clip = clip.std.SetFrameProps(_Transfer={1 if matrix_s == '709' else 16})",
            "",
            "# Handle bit depth conversion if needed",
            "if clip.format.bits_per_sample < 10:",
            "    clip = clip.resize.Spline36(",
            "        format=vs.YUV444P16,",
            f"        matrix_in_s='{matrix_s}'",
            "    )",
            ""
        ])

     
        

        # Modify the script generation section to better handle scene detection
        if self.start_time_seconds > 0 or self.duration > 0:
            start_frame = int(self.start_time_seconds * self.fps)
            end_frame = start_frame + int(self.duration * self.fps) if self.duration > 0 else self.input_total_frames
            end_frame = min(end_frame, self.input_total_frames)
            script_content.append(f"clip = clip[{start_frame}:{end_frame}]")
            input_frames = end_frame - start_frame
        else:
            input_frames = self.input_total_frames

        # Remove the old vsmlrt RIFE code and replace with:
        if use_interpolation:
            script_content.extend([
                f"clip = core.resize.Lanczos(",
                "    clip,",
                "    filter_param_a=4,",  # Sharper Lanczos
                "    format=vs.YUV444P16,",  # Use 16-bit for better precision
                f"    matrix_in_s='{matrix_s}',",
                "    filter_param_a_uv=4",
                ")"
            ])
            
            
                
            source_fps = self.get_precise_fps()  # Get precise source FPS as Fraction
            target_fps = self.target_fps  # This should be a float or an integer
            slow_motion_mode = self.slow_motion_mode
            model_info = self.interpolation_model_dict.get(self.selected_interpolation_model, {})
            model = model_info['model']  # Now using the numeric model ID
            rife_params = self.rife_settings['rife']
            scene_detection_params = self.rife_settings['scene_detection']

            scene_change_threshold = scene_detection_params.get("scene_change_threshold", 11.0) / 100.0  # Reduced default from 9.5 to 7.0
            print(f"Scene change threshold: {scene_change_threshold}")

            # Content change detection settings
            content_change_threshold = scene_detection_params.get("content_change_threshold", 0.05)  # Reduced from 0.25
            print(f"Content change detection threshold: {content_change_threshold}")

            # Dark scene detection settings
            dark_threshold = scene_detection_params.get("dark_threshold", 0.15)  # Increased from 0.12

            # Bright scene detection settings
            bright_threshold = scene_detection_params.get("bright_threshold", 0.80)  # Reduced from 0.85

            # Motion detection settings
            motion_threshold = scene_detection_params.get("motion_threshold", 0.22)  # Reduced from 0.12

            # Still frame detection settings
            still_threshold = scene_detection_params.get("still_threshold", 0.02)  # Reduced from 0.06

            # Flash detection
            flash_threshold = scene_detection_params.get("flash_threshold", 0.08)  # Increased from 0.21
            print(f"Flash detection threshold: {flash_threshold}")

            # Add new parameter for blend radius in adaptive detection
            blend_radius = scene_detection_params.get("blend_radius", 3)  # New parameter for smoother transitions
            print(f"Blend radius: {blend_radius}")

            # Force interval for scene changes
            force_scene_change_interval = scene_detection_params.get("force_scene_change_interval", 150)
            
            model_name = self.selected_interpolation_model
            is_v4_model = any(x in model_name for x in ['v4.', 'v4_'])
            
            
            gpu_id = 0  # GPU ID for processing
            #skip_threshold = rife_params.get("skip_threshold", 60.0)
            #print(f"Skip threshold: {skip_threshold}")

            # Calculate the multiplier factors for RIFE
            def calculate_rife_factors(source_fps, target_fps):
                fps_factors = {
                    30: (5, 4),    # 1.25x
                    48: (2, 1),    # 2x
                    60: (5, 2),    # 2.5x
                    120: (5, 1),   # 5x
                    240: (10, 1),  # 10x
                    480: (20, 1),  # 20x
                    960: (40, 1)   # 40x
                }
                if target_fps in fps_factors:
                    return fps_factors[target_fps]
                multiplier = Fraction(target_fps) / Fraction(source_fps)
                multiplier = multiplier.limit_denominator(10)
                return (multiplier.numerator, multiplier.denominator)

            if is_v4_model:
                if slow_motion_mode != "Disabled":
                    if "4x" in slow_motion_mode:
                        factor_num, factor_den = 4, 1
                    elif "2x" in slow_motion_mode:
                        factor_num, factor_den = 2, 1
                    else:
                        factor_num, factor_den = 2, 1
                else:
                    factor_num, factor_den = calculate_rife_factors(float(source_fps), target_fps)
            else:
                factor_num, factor_den = None, None  # Do not apply for non-v4.x models

            print(f"RIFE factors: {factor_num}/{factor_den}")

            # This is the complete integration - replace your existing scene detection and RIFE code with this:

            script_content.extend([
                "import functools",
                "",
                "def adaptive_scene_detection(clip, debug=False, base_threshold=0.08, blend_radius=2, ",
                "                          content_threshold=0.12, flash_threshold=0.18, dark_threshold=0.16,",
                "                          bright_threshold=0.80, motion_threshold=0.01, still_threshold=0.03,",
                "                          force_interval=240):",
                "    # Create analysis clips with various preprocessors",
                "    src = clip",
                "    original_format = src.format.id  # Store original format for consistency",
                "    # Ensure compatible format for analysis",
                "    if src.format.id not in [vs.YUV420P8, vs.YUV420P10, vs.YUV444P8, vs.YUV444P10]:",
                "        src = core.resize.Bilinear(src, format=vs.YUV420P8)",
                "    ",
                "    # Basic plane stats for luminance analysis",
                "    stats_clip = core.std.PlaneStats(src)",
                "    ",
                "    # Create blurred version for noise reduction",
                "    blur_clip = core.std.Convolution(stats_clip, matrix=[1, 2, 1, 2, 4, 2, 1, 2, 1])",
                "    ",
                "    # Create edge detection for motion analysis",
                "    try:",
                "        # Use more sensitive parameters for TCanny to detect edges better",
                "        edges_clip = core.tcanny.TCanny(src, sigma=1.0, mode=1, planes=0)",
                "        # Important: normalize the edge values to make them more meaningful",
                "        edges_clip = core.std.Expr([edges_clip], 'x 65535 / 255 *')",
                "        edges_clip = core.std.PlaneStats(edges_clip)",
                "        has_edge_detection = True",
                "    except:",
                "        try:",
                "            # Make Sobel more sensitive to catch finer edges",
                "            edges_clip = core.std.Sobel(src, planes=0)",
                "            # Normalize the edge values here too",
                "            edges_clip = core.std.Expr([edges_clip], 'x 255 /')",
                "            edges_clip = core.std.PlaneStats(edges_clip)",
                "            has_edge_detection = True",
                "        except:",
                "            edges_clip = stats_clip",
                "            has_edge_detection = False",
                "    ",
                "    # Improved motion detection using pixel differences",
                "    if src.num_frames > 1:",
                "        try:",
                "            # Calculate absolute pixel differences between consecutive frames",
                "            diff_prev = core.std.Expr([src[1:], src[:-1]], 'x y - abs')",
                "            diff_prev = core.std.PlaneStats(diff_prev)",
                "            ",
                "            if src.num_frames > 2:",
                "                diff_next = core.std.Expr([src[:-1], src[1:]], 'x y - abs')",
                "                diff_next = core.std.PlaneStats(diff_next)",
                "            else:",
                "                diff_next = diff_prev",
                "            ",
                "            motion_clip = diff_prev",
                "            has_motion_detection = True",
                "        except Exception as e:",
                "            print(f'Motion detection setup failed: {e}')",
                "            motion_clip = stats_clip",
                "            has_motion_detection = False",
                "    else:",
                "        motion_clip = stats_clip",
                "        has_motion_detection = False",
                "    ",
                "    # Use core.misc.SCDetect as a starting point",
                "    try:",
                "        scdetect_clip = core.misc.SCDetect(src, threshold=base_threshold)",
                "        has_scdetect = True",
                "    except:",
                "        scdetect_clip = src",
                "        has_scdetect = False",
                "    ",
                "    # Store scene change information",
                "    scene_changes = []",
                "    frames_since_last_sc = 0",
                "    last_scene_strength = 0",
                "    last_motion_values = []",
                "    import math",
                "",
                "    def create_motion_mask(frame1, frame2, threshold=0.1):",
                "        # Ensure frame1 and frame2 have the same format",
                "        if frame1.format.id != frame2.format.id:",
                "            frame2 = core.resize.Bilinear(frame2, format=frame1.format.id)",
                "        # Create a mask based on pixel differences",
                "        diff = core.std.Expr([frame1, frame2], 'x y - abs')",
                "        # Instead of threshold, use a very soft scaling that won't create hard edges",
                "        # This completely eliminates the black/white effect",
                "        mask = core.std.Expr(diff, f'x {threshold*0.25} / 0.4 min')",
                "        # Make sure mask has the right format for merging (YUV/RGB same as source)",
                "        mask = core.resize.Bilinear(mask, format=frame1.format.id)",
                "        # Gentle blur instead of expansion - this prevents artifacts",
                "        mask = core.std.BoxBlur(mask, hradius=4, vradius=4, planes=[0, 1, 2])",
                "        # Apply second blur pass for extra smoothness",
                "        mask = core.std.BoxBlur(mask, hradius=2, vradius=2, planes=[0, 1, 2])",
                "        return mask",
                "    ",
                "    # Function for frame analysis with adaptive blending",
                "    def analyze_frame_adaptive(n, f, clip, stats_clip, blur_clip, edges_clip, motion_clip, scdetect_clip):",
                "        nonlocal scene_changes, frames_since_last_sc, last_scene_strength, last_motion_values",
                "        try:",
                "            result = clip[n]",
                "            ",
                "            # Clear scene change properties",
                "            result = core.std.SetFrameProp(result, prop='_SceneChange', intval=0)",
                "            result = core.std.SetFrameProp(result, prop='_SceneChangePrev', intval=0)",
                "            result = core.std.SetFrameProp(result, prop='_SceneChangeNext', intval=0)",
                "            result = core.std.SetFrameProp(result, prop='_SceneStrength', floatval=0.0)",
                "            result = core.std.SetFrameProp(result, prop='_BlendAmount', floatval=0.0)",
                "            ",
                "            # Get current frame statistics",
                "            curr_frame = stats_clip.get_frame(n)",
                "            curr_y = curr_frame.props.get('PlaneStatsAverage', 0)",
                "            curr_diff = curr_frame.props.get('PlaneStatsDiff', 0)",
                "            ",
                "            is_scene_change = False",
                "            scene_change_strength = 0.0",
                "            reason = []",
                "            ",
                "            if n > 0 and n < clip.num_frames - 1:",
                "                prev_frame = stats_clip.get_frame(n-1)",
                "                next_frame = stats_clip.get_frame(n+1)",
                "                prev_y = prev_frame.props.get('PlaneStatsAverage', 0)",
                "                next_y = next_frame.props.get('PlaneStatsAverage', 0)",
                "                ",
                "                diff_prev = abs(curr_y - prev_y)",
                "                diff_next = abs(curr_y - next_y)",
                "                prev_next_diff = abs(prev_y - next_y)",
                "                ",
                "                # Get motion amount using average pixel difference",
                "                if has_motion_detection:",
                "                    motion_frame = motion_clip.get_frame(n)",
                "                    motion_amount = motion_frame.props.get('PlaneStatsAverage', 0)",  # Use Average instead of Diff
                "                else:",
                "                    motion_amount = (diff_prev + diff_next) / 2",
                "                ",
                "                # Update motion tracking",
                "                last_motion_values.append(motion_amount)",
                "                if len(last_motion_values) > 15:",
                "                    last_motion_values.pop(0)",
                "                ",
                "                # Check for continuous high motion",
                "                is_continuous_motion = False",
                "                if len(last_motion_values) >= 3:",
                "                    high_motion_count = sum(1 for m in last_motion_values if m > motion_threshold)",
                "                    if high_motion_count >= 2:",
                "                        is_continuous_motion = True",
                "                        reason.append('ACTION_SEQ')",
                "                ",
                "                    if is_continuous_motion and 'ACTION_SEQ' in reason:",
                "                        try:",
                "                            # Modified action sequence handling to prevent white flashes",
                "                            # Calculate a very conservative blend weight",
                "                            motion_intensity = sum(last_motion_values) / len(last_motion_values)",
                "                            blend_weight = min(0.15, motion_intensity * 0.05)",
                "                            ",
                "                            # Look ahead for a more stable frame with lower motion",
                "                            best_frame = None",
                "                            lowest_motion = float('inf')",
                "                            look_ahead = min(2, clip.num_frames - n)  # Reduce look-ahead range",
                "                            ",
                "                            for i in range(1, look_ahead):",
                "                                try:",
                "                                    # Check motion in potential frames",
                "                                    if n+i < motion_clip.num_frames:",
                "                                        future_motion = motion_clip.get_frame(n+i).props.get('PlaneStatsAverage', 0)",
                "                                        ",
                "                                        # Find frame with lowest motion",
                "                                        if future_motion < lowest_motion:",
                "                                            lowest_motion = future_motion",
                "                                            best_frame = clip[n+i]",
                "                                except:",
                "                                    pass",
                "                            ",
                "                            # Extremely gentle blending if a good frame is found",
                "                            if best_frame is not None:",
                "                                # Ensure format compatibility",
                "                                if result.format.id != best_frame.format.id:",
                "                                    best_frame = core.resize.Bilinear(best_frame, format=result.format.id)",
                "                                ",
                "                                # For bright scenes, use almost no blending to prevent white flashes",
                "                                if curr_y > bright_threshold * 0.7:",
                "                                    blend_weight = min(blend_weight, 0.05)",
                "                                    reason.append('BRIGHT_CONSERVE')",
                "                                ",
                "                                # Use very subtle, light blending",
                "                                result = core.std.Merge(result, best_frame, weight=[blend_weight])",
                "                                reason.append('ACTION_SEQ_LIGHT_BLEND')",
                "                        except:",
                "                            # Fallback logging if blending fails",
                "                            reason.append('ACTION_SEQ_BLEND_FAILED')",
                "                ",
                "                # Edge-based motion pattern - lower thresholds to catch more subtle changes",
                "                edge_diff_pattern = False",
                "                if has_edge_detection and n >= 3 and n < clip.num_frames - 3:",
                "                    # Get raw edge difference values with much lower threshold",
                "                    edge_diffs = [abs(edges_clip.get_frame(i).props.get('PlaneStatsDiff', 0) - ",
                "                                     edges_clip.get_frame(i+1).props.get('PlaneStatsDiff', 0)) ",
                "                                 for i in range(n-3, n+2)]",
                "                    # Much lower threshold to detect subtle edge changes",
                "                    high_edge_changes = sum(1 for e in edge_diffs if e > 0.001)",
                "                    if high_edge_changes >= 2:",
                "                        edge_diff_pattern = True",
                "                        reason.append('EDGE_PATTERN')",
                "                        is_continuous_motion = True",
                "                ",
                "                if has_edge_detection:",
                "                    edge_frame = edges_clip.get_frame(n)",
                "                    # Get both statistical measures",
                "                    edge_amount = edge_frame.props.get('PlaneStatsDiff', 0)",
                "                    edge_avg = edge_frame.props.get('PlaneStatsAverage', 0)",
                "                    # If edge_amount is too low, use edge_avg instead",
                "                    if edge_amount < 0.001:",
                "                        edge_amount = edge_avg * 10  # Scale up to make more visible",
                "                else:",
                "                    edge_amount = 0",
                "                ",
                "                # SCDetect check",
                "                is_scdetect = False",
                "                if has_scdetect:",
                "                    scdetect_frame = scdetect_clip.get_frame(n)",
                "                    is_scdetect = scdetect_frame.props.get('_SceneChangeNext', 0) or scdetect_frame.props.get('SceneChange', 0)",
                "                    if is_continuous_motion and is_scdetect:",
                "                        is_scdetect = False",
                "                        reason.append('MOTION_OVERRIDE')",
                "                ",
                "                is_dark_scene = curr_y < dark_threshold",
                "                is_bright_scene = curr_y > bright_threshold",
                "                ",
                "                # Flash detection",
                "                is_flash = False",
                "                if not is_dark_scene:",
                "                    rapid_brightness_change = diff_prev > flash_threshold and diff_next > flash_threshold",
                "                    brightness_spike = curr_y > prev_y * 1.5 and curr_y > next_y * 1.5",
                "                    if rapid_brightness_change or (brightness_spike and prev_next_diff < 0.1):",
                "                        is_flash = True",
                "                        reason.append('FLASH')",
                "                ",
                "                # Content change detection with action sequence filtering",
                "                content_change_score = 0",
                "                if n >= 2 and n < clip.num_frames - 2 and not is_continuous_motion:",
                "                    # STRICT check to prevent false CONTENT flags during action sequences",
                "                    # Additional check for any recent high motion - prevents false content flags",
                "                    recent_high_motion = False",
                "                    if len(last_motion_values) >= 5:",
                "                        # If ANY recent frame had significant motion, don't flag as content change",
                "                        recent_high_motion = any(m > motion_threshold * 0.75 for m in last_motion_values[-5:])",
                "                    ",
                "                    if not recent_high_motion:",
                "                        frames_context = [stats_clip.get_frame(i) for i in range(n-2, n+3)]",
                "                        y_values = [f.props.get('PlaneStatsAverage', 0) for f in frames_context]",
                "                        ",
                "                        # Add variance check to prevent false positives in motion scenes",
                "                        frame_variances = [f.props.get('PlaneStatsDiff', 0) for f in frames_context]",
                "                        avg_variance = sum(frame_variances) / len(frame_variances)",
                "                        max_variance = max(frame_variances)",
                "                        ",
                "                        # Stricter pattern requirements",
                "                        prev_pattern = abs(y_values[0] - y_values[1]) < content_threshold * 0.3",
                "                        next_pattern = abs(y_values[3] - y_values[4]) < content_threshold * 0.3",
                "                        curr_change = abs(y_values[1] - y_values[3]) > content_threshold * 1.2",
                "                        ",
                "                        # Much stricter variance conditions",
                "                        # Ensures that the scene is truly stable before and after",
                "                        if (prev_pattern and next_pattern and curr_change and ",
                "                            avg_variance < 0.05 and max_variance < 0.1):",
                "                            content_change_score += 1.0",
                "                            reason.append('CONTENT')",
                "                ",
                "                # Motion-based Rapid Image Slide Detection",
                "                slide_score = 0",
                "                if n >= 3 and n < clip.num_frames - 3:",
                "                    # Use motion clip for precise change detection",
                "                    # Look at multiple frames in motion tracking",
                "                    motion_frames = [motion_clip.get_frame(i) for i in range(n-3, n+4)]",
                "                    motion_values = [f.props.get('PlaneStatsAverage', 0) for f in motion_frames]",
                "                    motion_diffs = [abs(motion_values[i] - motion_values[i-1]) for i in range(1, len(motion_values))]",
                "                    ",
                "                    # Key criteria for ultra-fast image slides:",
                "                    # 1. Extremely low overall motion",
                "                    # 2. Sudden, massive motion change between consecutive frames",
                "                    ",
                "                    # Check for consistently near-zero motion across frames",
                "                    low_motion_count = sum(1 for mv in motion_values if mv < 0.05)",
                "                    ",
                "                    # Detect extreme motion jumps between frames",
                "                    motion_jumps = [diff for diff in motion_diffs if diff > 0.5]",
                "                    ",
                "                    # Stricter slide detection using motion tracking",
                "                    if (low_motion_count >= 5 and  # Mostly static frames",
                "                        len(motion_jumps) >= 2 and  # Multiple sudden motion changes",
                "                        max(motion_jumps) > 1.0):  # Extreme motion jump",
                "                        # Additional cross-verification with luminance",
                "                        slide_frames = [stats_clip.get_frame(i) for i in range(n-3, n+4)]",
                "                        slide_y_values = [f.props.get('PlaneStatsAverage', 0) for f in slide_frames]",
                "                        slide_diffs = [abs(slide_y_values[i] - slide_y_values[i-1]) for i in range(1, len(slide_y_values))]",
                "                        ",
                "                        # Luminance change verification",
                "                        if max(slide_diffs) > content_threshold * 1.5:",
                "                            slide_score = 1.0",
                "                            reason.append('ULTRAFAST_SLIDE')",
                "                ",
                "                # Character motion in dark scenes detection",
                "                character_motion_score = 0",
                "                if is_dark_scene and has_edge_detection:",
                "                    # Check if there's significant edge change but limited brightness change",
                "                    if edge_amount > 0.01 and (diff_prev < 0.1 and diff_next < 0.1):",
                "                        # Use a lower motion threshold for dark scenes",
                "                        dark_motion_threshold = motion_threshold * 0.5",
                "                        if motion_amount > dark_motion_threshold:",
                "                            character_motion_score = 0.7",
                "                            reason.append('DARK_MOTION')",
                "                            is_continuous_motion = True",
                "                ",
                "                # Enhanced character motion detection (more aggressive)",
                "                if is_dark_scene and not is_continuous_motion:",
                "                    # 1. Lower thresholds specifically for dark scenes",
                "                    ultra_dark_motion_threshold = motion_threshold * 0.2  # Even lower threshold",
                "                    ",
                "                    # 2. Check for any motion at all in dark scenes",
                "                    if motion_amount > ultra_dark_motion_threshold:",
                "                        # 3. Look for consistent small changes across frames",
                "                        small_motion_count = sum(1 for m in last_motion_values if m > ultra_dark_motion_threshold)",
                "                        if small_motion_count >= 2:",
                "                            is_continuous_motion = True",
                "                            reason.append('ENHANCED_DARK_MOTION')",
                "                    ",
                "                    # 4. Special handling for edge detection in dark scenes",
                "                    if has_edge_detection and n >= 2 and n < clip.num_frames - 2:",
                "                        # Get edge stats for multiple frames",
                "                        edge_values = [edges_clip.get_frame(i).props.get('PlaneStatsDiff', 0) for i in range(n-2, n+3)]",
                "                        # Any significant variation in edges indicates motion",
                "                        edge_variations = [abs(edge_values[i] - edge_values[i-1]) for i in range(1, len(edge_values))]",
                "                        if any(v > 0.005 for v in edge_variations):  # Much lower threshold",
                "                            is_continuous_motion = True",
                "                            reason.append('EDGE_VARIATION')",
                "                ",
                "                # Special handling for dark scenes with bright points (flares)",
                "                if is_dark_scene and not is_continuous_motion:",
                "                    # Check for bright points in overall dark scene",
                "                    if curr_diff > 0.01:  # High variance in a dark scene indicates flares/bright points",
                "                        is_continuous_motion = True",
                "                        reason.append('DARK_FLARES')",
                "                ",
                "                # Motion-based scene change",
                "                motion_change_score = 0",
                "                if motion_amount > motion_threshold * 2 and not is_continuous_motion:",
                "                    motion_change_score += 0.7",
                "                    reason.append('MOTION')",
                "                elif is_continuous_motion:",
                "                    motion_change_score = 0",
                "                ",
                "                # Still scenes",
                "                still_scene_score = 0",
                "                if motion_amount < still_threshold:",
                "                    if content_change_score > 0.8:",
                "                        still_scene_score += 0.9",
                "                        reason.append('STILL')",
                "                ",
                "                # Brightness shift",
                "                brightness_shift_score = 0",
                "                if abs(prev_y - curr_y) > 0.25 or abs(curr_y - next_y) > 0.25:",
                "                    brightness_shift_score += 0.8",
                "                    reason.append('BRIGHT_SHIFT')",
                "                ",
                "                # Better scene change score calculation",
                "                factor_count = len([s for s in [content_change_score, motion_change_score, still_scene_score, brightness_shift_score, slide_score, character_motion_score] if s > 0])",
                "                combined_score = max(content_change_score, motion_change_score, still_scene_score, brightness_shift_score, slide_score, character_motion_score)",
                "                if factor_count > 1:",
                "                    combined_score = min(1.0, combined_score + 0.15 * factor_count)",
                "                ",
                "                if is_scdetect and not is_continuous_motion:",
                "                    # Make sure base_threshold directly influences this score",
                "                    combined_score = max(combined_score, 1.0 - base_threshold)",
                "                    reason.append('SCDETECT')",
                "                ",
                "                # Adjust continuous motion scores",
                "                if is_continuous_motion:",
                "                    # Override content detection completely in continuous motion",
                "                    if 'CONTENT' in reason:",
                "                        reason.remove('CONTENT')",
                "                        content_change_score = 0",
                "                    combined_score *= 0.4",
                "                ",
                "                # Adjust bright scene handling",
                "                if is_bright_scene:",
                "                    # Override content detection in very bright scenes",
                "                    if 'CONTENT' in reason:",
                "                        reason.remove('CONTENT')",
                "                        content_change_score = 0",
                "                        reason.append('BRIGHT_OVERRIDE')",
                "                ",
                "                frames_since_last_sc += 1",
                "                if frames_since_last_sc >= force_interval and not is_continuous_motion:",
                "                    combined_score = 1.0",
                "                    reason.append('FORCED')",
                "                ",
                "                scene_change_threshold = base_threshold",
                "                if is_flash and combined_score < 0.6:",
                "                    combined_score = min(combined_score, 0.3)",
                "                ",
                "                if combined_score > scene_change_threshold:",
                "                    is_scene_change = True",
                "                    scene_change_strength = combined_score",
                "                    frames_since_last_sc = 0",
                "                    scene_changes.append(n)",
                "                    last_scene_strength = scene_change_strength",
                "                ",
                "                result = core.std.SetFrameProp(result, prop='_SceneStrength', floatval=scene_change_strength)",
                "                ",
                "                # Adaptive blend amount with bright scene protection",
                "                blend_amount = 0.0",
                "                for sc_frame in scene_changes:",
                "                    if sc_frame >= n - blend_radius and sc_frame <= n + blend_radius:",
                "                        # Use very gentle distance falloff",
                "                        distance = abs(n - sc_frame) / blend_radius",
                "                        # Reduced blend effect overall",
                "                        frame_blend = 0.4 * (1.0 - min(1.0, distance))",
                "                        # Scale down further for bright scenes",
                "                        if curr_y > bright_threshold * 0.6:",  
                "                            frame_blend *= 0.2",
                "                        blend_amount = max(blend_amount, frame_blend)",
                "                ",
                "                # Hard cap blend amount to prevent artifacts",
                "                blend_amount = min(0.3, blend_amount)",
                "                ",
                "                while len(scene_changes) > 20:",
                "                    scene_changes.pop(0)",
                "                ",
                "                result = core.std.SetFrameProp(result, prop='_BlendAmount', floatval=blend_amount)",
                "                ",
                "                if is_scene_change:",
                "                    result = core.std.SetFrameProp(result, prop='_SceneChange', intval=1)",
                "                    result = core.std.SetFrameProp(result, prop='_SceneChangePrev', intval=1)",
                "                    result = core.std.SetFrameProp(result, prop='_SceneChangeNext', intval=1)",
                "                ",
                "                if debug:",
                "                    # More detailed debug output with better edge visualization",
                "                    motion_text = f'Motion={motion_amount:.6f}'",
                "                    # Format edge amount to be more visible even when small",
                "                    edge_text = f'Edge={edge_amount:.10f}' if has_edge_detection else ''",
                "                    dark_text = f'Dark={is_dark_scene}' if is_dark_scene else ''",
                "                    bright_text = f'Bright={is_bright_scene}' if is_bright_scene else ''",
                "                    score_text = f'Score={combined_score:.4f}'",
                "                    blend_text = f'Blend={blend_amount:.2f}'",
                "                    ",
                "                    if is_scene_change:",
                "                        result = core.text.Text(result, 'Frame {}: SC={:.2f} {} {} {} {} {}'.format(",
                "                            n, scene_change_strength, motion_text, edge_text, dark_text, bright_text, '+'.join(reason)))",
                "                    elif is_continuous_motion:",
                "                        result = core.text.Text(result, 'Frame {}: ACTION_SEQ {} {} {} {} {}'.format(",
                "                            n, motion_text, edge_text, dark_text, bright_text, '+'.join(reason)))",
                "                    else:",
                "                        result = core.text.Text(result, 'Frame {}: {} {} {} {} {} {}'.format(",
                "                            n, motion_text, edge_text, dark_text, bright_text, score_text, blend_text))",
                "            ",
                "            return result",
                "        except Exception as e:",
                "            print(f'Error analyzing frame {n}: {e}')",
                "            return clip[n]",
                "    ",
                "    # Apply frame evaluation",
                "    analyzed_clip = core.std.FrameEval(",
                "        clip,",
                "        functools.partial(analyze_frame_adaptive, ",
                "                         clip=clip, stats_clip=stats_clip, blur_clip=blur_clip, ",
                "                         edges_clip=edges_clip, motion_clip=motion_clip, scdetect_clip=scdetect_clip),",
                "        prop_src=[stats_clip, motion_clip]",
                "    )",
                "    ",
                "    return analyzed_clip",
                "",
                "# Apply the adaptive scene detection with parameters customized for your content",
                "clip = adaptive_scene_detection(",
                "    clip,",
                "    debug=False,",
                f"    base_threshold={scene_change_threshold},", 
                f"    blend_radius={scene_detection_params.get('blend_radius', 3)},",
                f"    content_threshold={scene_detection_params.get('content_change_threshold', 0.02)},",
                f"    flash_threshold={scene_detection_params.get('flash_threshold', 0.08)},",
                f"    dark_threshold={scene_detection_params.get('dark_threshold', 0.16)},",
                f"    bright_threshold={scene_detection_params.get('bright_threshold', 0.80)},",
                f"    motion_threshold={scene_detection_params.get('motion_threshold', 0.20)},",
                f"    still_threshold={scene_detection_params.get('still_threshold', 0.01)},",
                f"    force_interval={scene_detection_params.get('force_scene_change_interval', 150)}",
                ")",
                "",
                "# Convert to RGBS for RIFE",
                "clip = core.resize.Spline36(",
                "    clip,",
                "    format=vs.RGBS,",
                f"    matrix_in_s='{matrix_s}',",
                "    filter_param_a=2",
                ")",
                "",
                "# Force RIFE to respect scene changes",
                "clip = core.rife.RIFE(",
                "    clip=clip,",
                f"    model={model},",
                f"    gpu_id={gpu_id},"
            ])

            # Keep your existing RIFE parameters section intact
            if is_v4_model:
                script_content.extend([
                    f"    factor_num={factor_num},",
                    f"    factor_den={factor_den},",
                ])

            script_content.extend([
                f"    gpu_thread={rife_params.get('gpu_thread', 2)},",
                #f"    skip={rife_params.get('skip', False)},",
                #f"    skip_threshold={rife_params.get('skip_threshold', 60.0)},",
                #f"    tta={rife_params.get('tta', False)},",
                f"    uhd={rife_params.get('uhd', False)},",
                f"    sc={rife_params.get('sc', True)}",
                ")"
            ])                  
                                                                
                
         
         
            print(f"Selected Smooth Motion Option: {self.apply_smooth_motion}")

            # Calculate the proper target fps for SVPFlow based on slowmotion settings
            if slow_motion_mode != "Disabled":
                # For slowmotion, always use proper multiplier rate for frame creation
                slowmotion_multiplier = 4 if "4x" in slow_motion_mode else 2
                svp_target_fps = float(source_fps) * slowmotion_multiplier
                print(f"Using higher SVP target FPS: {svp_target_fps} for slowmotion processing")
            else:
                # For standard mode, use the requested target FPS
                svp_target_fps = target_fps

            if self.apply_smooth_motion != "Disabled":
                # Handle Force Motion AI
                if self.apply_smooth_motion == "Force Motion AI":
                    tolerance = 0.001
                    fps_float = float(source_fps)
                    valid_fps = [12, 15, 24, 30, 48]
                    
                    print(f"Debug - Current source_fps: {fps_float}, Type: {type(fps_float)}")
                    print(f"Debug - Comparing FPS {fps_float} with valid FPS values")
                    
                    matched_fps = any(abs(fps_float - valid_fps) < tolerance for valid_fps in [12, 15, 24, 30, 48])
                    
                    if matched_fps:
                        print(f"Applying Force Motion AI with source_fps: {fps_float}")
                        
                        super_params = "{scale:{up:2},pel:1,gpu:1}"  # Reduced pel for speed, removed down scaling
                        
                        analyse_params = "{gpu:1,vectors:2,block:{w:16,h:16,overlap:2},main:{levels:3,search:{type:4,distance:12,sort:true,satd:false,coarse:{type:4,distance:-8,satd:false,trymany:false,bad:{sad:2000,range:-12}}},penalty:{lambda:3.0,plevel:1.3,lsad:3000,pnew:30,pglobal:30,pzero:50}},refine:[{thsad:400,search:{type:3,distance:4}}]}"
                        
                        # Fixed: Use scene.mode:0 for slowmotion to avoid the error
                        smooth_scene_mode = 0 if slow_motion_mode != "Disabled" else 1
                        
                        smooth_params = f"{{rate:{{num:{svp_target_fps},den:1,abs:true}},algo:13,cubic:0,gpu:1,gpuid:0,linear:false,mask:{{cover:40,area:30,area_sharp:1.2}},scene:{{mode:{smooth_scene_mode},blend:true,limits:{{m1:1200,m2:2400,scene:3000,zero:100,blocks:15}}}}}}"
                        
                        script_content.extend([
                            "# SVPFlow smooth motion processing", 
                            f"clip = core.resize.Bicubic(clip=clip, format=vs.YUV420P8, matrix_s='{matrix_s}')",  # Changed to Bicubic for speed
                            f"super = core.svp1.Super(clip, \"{super_params}\")",
                            f"vectors = core.svp1.Analyse(super['clip'], super['data'], clip, \"{analyse_params}\")",
                            f"clip = core.svp2.SmoothFps(clip, super['clip'], super['data'], vectors['clip'], vectors['data'], \"{smooth_params}\")",
                            # We'll set the FPS at the end for consistent handling
                        ])
                        print("Force Motion AI processing added successfully")
                    else:
                        print(f"Warning: Source FPS {fps_float} doesn't match any valid Force Motion AI FPS values {valid_fps}")
                
                # Handle quality presets
                elif self.apply_smooth_motion == "Low":
                    print("Applying Low quality preset")
                    super_params = "{scale:{up:2},pel:1,gpu:1}"  # Basic scaling, pel:1 for speed
                    analyse_params = "{gpu:1,vectors:2,block:{w:16,h:16,overlap:2},main:{levels:2,search:{type:4,distance:8,sort:true,satd:false,coarse:{type:4,distance:-6,satd:false,trymany:false,bad:{sad:2000,range:-8}}},penalty:{lambda:2.0,plevel:1.2,lsad:2000,pnew:25,pglobal:25,pzero:40}},refine:[{thsad:500,search:{type:3,distance:4}}]}"
                    
                    # Fixed: Use scene.mode:0 for slowmotion to avoid the error
                    smooth_scene_mode = 0 if slow_motion_mode != "Disabled" else 1
                    
                    smooth_params = f"{{rate:{{num:{svp_target_fps},den:1,abs:true}},algo:13,cubic:0,gpu:1,gpuid:0,linear:false,mask:{{cover:30,area:20,area_sharp:1.0}},scene:{{mode:{smooth_scene_mode},blend:true,limits:{{m1:1000,m2:2000,scene:2500,zero:100,blocks:15}}}}}}"
                    
                    script_content.extend([
                        "# SVPFlow smooth motion processing",
                        f"clip = core.resize.Bicubic(clip, format=vs.YUV420P8, matrix_s='{matrix_s}')",
                        f"super = core.svp1.Super(clip, \"{super_params}\")",
                        f"vectors = core.svp1.Analyse(super['clip'], super['data'], clip, \"{analyse_params}\")",
                        f"clip = core.svp2.SmoothFps(clip, super['clip'], super['data'], vectors['clip'], vectors['data'], \"{smooth_params}\")",
                        # We'll set the FPS at the end for consistent handling
                    ])
                
                elif self.apply_smooth_motion == "Medium":
                    print("Applying Medium quality preset")
                    super_params = "{scale:{up:2},pel:2,gpu:1}"  # Increased pel for better accuracy
                    analyse_params = "{gpu:1,vectors:2,block:{w:12,h:12,overlap:2},main:{levels:3,search:{type:4,distance:12,sort:true,satd:false,coarse:{type:4,distance:-8,satd:false,trymany:true,bad:{sad:2000,range:-12}}},penalty:{lambda:3.0,plevel:1.3,lsad:3000,pnew:30,pglobal:30,pzero:50}},refine:[{thsad:400,search:{type:3,distance:4}}]}"
                    
                    # Fixed: Use scene.mode:0 for slowmotion to avoid the error
                    smooth_scene_mode = 0 if slow_motion_mode != "Disabled" else 1
                    
                    smooth_params = f"{{rate:{{num:{svp_target_fps},den:1,abs:true}},algo:13,cubic:0,gpu:1,gpuid:0,linear:false,mask:{{cover:40,area:30,area_sharp:1.2}},scene:{{mode:{smooth_scene_mode},blend:true,limits:{{m1:1200,m2:2400,scene:3000,zero:100,blocks:15}}}}}}"
                    
                    script_content.extend([
                        "# SVPFlow smooth motion processing",
                        f"clip = core.resize.Spline36(clip=clip, format=vs.YUV420P8, matrix_s='{matrix_s}')",
                        f"super = core.svp1.Super(clip, \"{super_params}\")",
                        f"vectors = core.svp1.Analyse(super['clip'], super['data'], clip, \"{analyse_params}\")",
                        f"clip = core.svp2.SmoothFps(clip, super['clip'], super['data'], vectors['clip'], vectors['data'], \"{smooth_params}\")",
                        # We'll set the FPS at the end for consistent handling
                    ])
                
                elif self.apply_smooth_motion == "High":
                    print("Applying GPU-Optimized High quality preset for enhanced motion")
                    # Optimized super parameters for sharper motion
                    super_params = "{scale:{up:2,down:2},pel:2,gpu:1}"
                    
                    # Enhanced analysis parameters specifically for smoother parallel motion
                    analyse_params = "{gpu:1,vectors:3,block:{w:8,h:8,overlap:2},main:{levels:3,search:{type:4,distance:16,sort:true,satd:false,coarse:{type:4,distance:-12,satd:true,trymany:true,bad:{sad:1500,range:-16}}},penalty:{lambda:3.5,plevel:1.4,lsad:3000,pnew:25,pglobal:25,pzero:40}},refine:[{thsad:300,search:{type:4,distance:6}}]}"
                    
                    # Specialized smoothing parameters with better motion handling
                    smooth_params = f"{{rate:{{num:{target_fps},den:1,abs:true}},algo:13,cubic:0,gpu:1,gpuid:0,linear:true,mask:{{cover:60,area:50,area_sharp:1.4}},scene:{{mode:1,blend:true,limits:{{m1:1400,m2:2600,scene:3500,zero:100,blocks:15}}}}}}"
                    
                    script_content.extend([
                        "# SVPFlow smooth motion processing with optimized parameters", 
                        f"clip = core.resize.Spline36(clip=clip, format=vs.YUV420P8, matrix_s='{matrix_s}')",
                        
                        # Remove the bilateral filter - SVP's internal processing is usually sufficient
                        # and this was causing extra processing time
                        
                        # Remove DFTTest which was causing major slowdown without significant quality improvement
                        
                        # Standard SVP processing with optimized parameters
                        f"super = core.svp1.Super(clip, \"{super_params}\")",
                        f"vectors = core.svp1.Analyse(super['clip'], super['data'], clip, \"{analyse_params}\")",
                        f"clip = core.svp2.SmoothFps(clip, super['clip'], super['data'], vectors['clip'], vectors['data'], \"{smooth_params}\")",
                        
                        # Simplified post-processing that's more efficient
                        # Only apply light smoothing to high-motion areas using SVP's motion data
                        "def adaptive_smooth(n, f, clip):",
                        "    # Use motion vector magnitude as a guide for where smoothing is needed",
                        "    motion_val = f.props.get('_MotionAmount', 0)",
                        "    if motion_val > 30:",  # Only smooth areas with significant motion
                        "        # Use a lighter convolution kernel that preserves more detail",
                        "        return core.std.Convolution(clip, matrix=[1, 1, 1, 1, 2, 1, 1, 1, 1], divisor=10)",
                        "    else:",
                        "        return clip",
                        "",
                        "# Apply the adaptive smoothing using motion data from SVP",
                        "clip = core.std.FrameEval(clip, functools.partial(adaptive_smooth, clip=clip), prop_src=clip)",
                        ""
                    ])
                
                elif self.apply_smooth_motion == "Ultra":
                    print("Applying Ultra quality preset")
                    super_params = "{scale:{up:2},pel:2,gpu:1}"  # Maximum quality scaling
                    analyse_params = "{gpu:1,vectors:3,block:{w:8,h:8,overlap:3},main:{levels:5,search:{type:4,distance:24,sort:true,satd:true,coarse:{type:4,distance:-16,satd:true,trymany:true,bad:{sad:1000,range:-20}}},penalty:{lambda:5.0,plevel:1.5,lsad:5000,pnew:40,pglobal:40,pzero:70}},refine:[{thsad:250,search:{type:4,distance:8}}]}"
                    
                    # Fixed: Use scene.mode:0 for slowmotion to avoid the error
                    smooth_scene_mode = 0 if slow_motion_mode != "Disabled" else 1
                    
                    smooth_params = f"{{rate:{{num:{svp_target_fps},den:1,abs:true}},algo:23,cubic:0,gpu:1,gpuid:0,linear:true,mask:{{cover:60,area:50,area_sharp:1.5}},scene:{{mode:{smooth_scene_mode},blend:true,limits:{{m1:1600,m2:2800,scene:4000,zero:100,blocks:15}}}}}}"
                    
                    script_content.extend([
                        "# SVPFlow smooth motion processing", 
                        f"clip = core.resize.Spline36(clip=clip, format=vs.YUV420P8, matrix_s='{matrix_s}')",
                        f"super = core.svp1.Super(clip, \"{super_params}\")",
                        f"vectors = core.svp1.Analyse(super['clip'], super['data'], clip, \"{analyse_params}\")",
                        f"clip = core.svp2.SmoothFps(clip, super['clip'], super['data'], vectors['clip'], vectors['data'], \"{smooth_params}\")",
                        # We'll set the FPS at the end for consistent handling
                    ])

            # UNIFIED FPS HANDLING FOR ALL MODES
            # This applies to both MotionAI and non-MotionAI paths
            if slow_motion_mode != "Disabled":
                # For slowmotion, we set the correct output FPS to get the slowmotion effect
                # In slowmotion mode, we want a clip that has more frames but plays at original speed
                slowmotion_multiplier = 4 if "4x" in slow_motion_mode else 2
                
                # For RIFE v4 models with slowmotion, make sure we have the right framerate
                if is_v4_model:
                    # RIFE has already created the right number of frames, just set correct playback speed
                    script_content.append(f"# Apply slowmotion effect for RIFE by setting original playback speed")
                    script_content.append(f"clip = core.std.AssumeFPS(clip, fpsnum={source_fps.numerator}, fpsden={source_fps.denominator})")
                else:
                    # For older RIFE models or when using Motion AI with slowmotion
                    # First make sure we have enough frames at the higher rate
                    script_content.append(f"# Create correct number of frames for slowmotion playback")
                    if self.apply_smooth_motion == "Disabled":
                        # If no MotionAI, we need to make sure we have enough frames first (simple AssumeFPS won't work)
                        # This affects the non-v4 RIFE case without Motion AI
                        script_content.append(f"# Ensure correct frame count for slowmotion")
                        script_content.append(f"clip = core.std.AssumeFPS(clip, fpsnum={int(svp_target_fps)}, fpsden=1)")
                    
                    # Now set the actual playback rate for the slowmotion effect
                    script_content.append(f"# Set slowmotion playback speed")
                    script_content.append(f"clip = core.std.AssumeFPS(clip, fpsnum={source_fps.numerator}, fpsden={source_fps.denominator})")
                
                print(f"Applied slowmotion mode: {slow_motion_mode} - Output has extra frames but plays at original fps")
            else:
                # Normal speed mode - set to target FPS
                script_content.append(f"# Set normal playback speed")
                script_content.append(f"clip = core.std.AssumeFPS(clip, fpsnum={target_fps}, fpsden=1)")
                print(f"Standard playback mode - Output fps: {target_fps}")

            # Update total frames calculation
            if is_v4_model:
                multiplier = Fraction(factor_num, factor_den)
                self.total_frames = int(input_frames * float(multiplier))
            elif slow_motion_mode != "Disabled":
                # For non-v4.x models with slowmotion, use the slowmotion multiplier
                slowmotion_multiplier = 4 if "4x" in slow_motion_mode else 2
                self.total_frames = int(input_frames * slowmotion_multiplier)
            else:
                # For non-v4.x models, use the default 2x multiplier
                self.total_frames = int(input_frames * 2)
            



      
      
            
        if using_waifu2x:
            model_info = self.waifu2x_model_dict.get(self.selected_waifu2x_model)
            if model_info and model_info['model'] is not None:  # Add this check
                script_content.extend([
                    "# Process with Waifu2x",
                    #f"clip = clip.resize.Spline36(format={rgb_format}, matrix_in_s={matrix_s})",
                    f"clip = clip.resize.Spline36(format={rgb_format})",
                    f"upscaled_clip = vsmlrt.SCUNet(",
                    "    clip=clip,",
                    f"    model=SCUNetModel.{model_info['model'].name},",
                    "    backend=Backend.TRT()",
                    ")",
                    "",
                    "# Convert back to original format if needed",
                    f"if upscaled_clip.format.id != {rgb_format}:",
                    f"    upscaled_clip = clip.resize.Spline36(format={rgb_format})",
                    "",
                    "# Convert upscaled_clip to RGBS for compatibility with Merge",
                    "if upscaled_clip.format.id != vs.RGBS:",
                    "    upscaled_clip = upscaled_clip.resize.Spline36(format=vs.RGBS)",
                    "",
                    "# Resize original clip to match upscaled clip dimensions and convert to RGBS",
                    "upscaled_width = upscaled_clip.width",
                    "upscaled_height = upscaled_clip.height",
                    f"clip_resized = clip.resize.Lanczos(width=upscaled_width, height=upscaled_height, format=vs.RGBS)",
                    "",
                    "# Ensure both clips have the same dimensions and format",
                    "if clip_resized.width != upscaled_clip.width or clip_resized.height != upscaled_clip.height:",
                    "    raise ValueError('Resized clip dimensions do not match upscaled clip dimensions')",
                    "if clip_resized.format.id != upscaled_clip.format.id:",
                    "    raise ValueError('Resized clip format does not match upscaled clip format')",
                    "",
                    "# Merge the resized and upscaled clips",
                    f"clip = core.std.Merge(clip_resized, upscaled_clip, weight={blend_value})",
                    "",
                    "# Convert back to the original format if necessary",
                    f"if clip.format.id != {rgb_format}:",
                    f"    clip = clip.resize.Spline36(format={rgb_format})",
                ])
           
       
        if using_upscale:
            logger.info("Starting upscale processing.")
            
            # Add debug prints
            print("[DEBUG] Post processing settings:", post_processing_settings)
            print("[DEBUG] Post processing model names:", list(post_processing_settings.keys()))
            
            if self.backend == 'dml':
                # For DML mode, always use RGBH format for ONNX models
                current_rgb_format = vs.RGBH
                print("[DEBUG] DML Mode - Using RGBH format for ONNX model")
            else:
                # For TRT mode, check engine path directly
                is_dejpeg = "DeJPEG 40-60" in self.engine_path
                print("[DEBUG] Engine path:", self.engine_path)
                print("[DEBUG] Is DeJPEG from engine path:", is_dejpeg)
                
                # For TRT, use original check for post-processing models
                use_rgbs = is_dejpeg or any("DeJPEG 40-60" in model_name 
                                           for model_name in post_processing_settings.keys())
                print("[DEBUG] Final use_rgbs value:", use_rgbs)
                current_rgb_format = vs.RGBS if use_rgbs else rgb_format
            
            print("[DEBUG] Selected format:", current_rgb_format)
            
            script_content.extend([
                # Initial RGB conversion
                "# Convert to required format for upscaling model",
                f"clip = core.resize.Bicubic(clip, format={current_rgb_format})",
                ""
            ])

            script_content.extend([
                "# Get source dimensions and SAR",
                "source_width = clip.width",
                "source_height = clip.height",
                "# Get SAR from source properties",
                "sar_num = clip.get_frame(0).props.get('_SARNum', 1)",
                "sar_den = clip.get_frame(0).props.get('_SARDen', 1)",
                "sar = sar_num / sar_den",
                "",
                "# Define common SD resolution configurations for fallback",
                "sd_configs = {",
                "    # PAL DVD/SD",
                "    (720, 576): {",
                "        '16:9': 16/9,  # PAL Anamorphic Widescreen (fixed ratio)",
                "        '4:3': 12/12,   # PAL Standard",
                "    },",
                "    # NTSC DVD/SD",
                "    (720, 480): {",
                "        '16:9': 40/33,  # NTSC Anamorphic Widescreen",
                "        '4:3': 10/11,   # NTSC Standard",
                "    },",
                "    # PAL Digital SD",
                "    (768, 576): {",
                "        '16:9': 64/45,  # Widescreen",
                "        '4:3': 16/15,   # Standard",
                "    },",
                "    # NTSC Digital SD",
                "    (640, 480): {",
                "        '16:9': 32/27,  # Widescreen",
                "        '4:3': 1.0,     # Standard (square pixels)",
                "    },",
                "    # DV/DVCAM",
                "    (720, 486): {",
                "        '16:9': 40/33,  # Widescreen",
                "        '4:3': 10/11,   # Standard",
                "    },",
                "}",
                "",
                "# Resolution key for lookup",
                "resolution_key = (source_width, source_height)",
                "",
                "# Initialize display width with source width",
                "display_width = source_width",
                "",
                "# For PAL DVD (720x576), force exact 16:9",
                "if resolution_key == (720, 576):",
                "    display_width = int(source_height * (16/9) + 0.5)",
                "    if display_width % 2 != 0:",
                "        display_width += 1",
                "elif sar != 1:",
                "    # Use SAR from source",
                "    display_width = int(source_width * sar + 0.5)",
                "elif resolution_key in sd_configs:",
                "    # Fallback to SD config if no SAR available",
                "    source_dar = source_width / source_height",
                "    target_aspect = '16:9' if source_dar > 4/3 else '4:3'",
                "    display_width = int(source_width * sd_configs[resolution_key][target_aspect] + 0.5)",
                "",
                "# Apply aspect ratio correction",
                "clip = core.resize.Spline36(",
                "    clip,",
                "    width=display_width,",
                "    height=source_height,",
                f"    format={current_rgb_format}",
                ")",
                "",
                "# Store corrected dimensions for upscaling",
                "corrected_width = clip.width",
                "corrected_height = clip.height",
                "",
            ])

            # Extract resolution from engine path
            engine_resolution = self.extract_resolution_from_engine_path(self.engine_path)
            if self.engine_path and "custom" in self.engine_path.lower() and engine_resolution:
                logger.info(f"Custom engine detected {engine_resolution[0]}x{engine_resolution[1]}, preserving aspect ratio")
                script_content.extend([
                    "# Scale based on engine dimensions while preserving aspect",
                    "current_width = clip.width",
                    "current_height = clip.height",
                    "current_aspect = current_width / current_height",
                    "",
                    f"# Calculate scale factor from engine dimensions ({engine_resolution[0]}x{engine_resolution[1]})",
                    "scale_factor = 2.0  # Default 2x scaling",
                    "",
                    "# Calculate new dimensions",
                    "new_width = int(current_width * scale_factor + 0.5)",
                    "new_height = int(current_height * scale_factor + 0.5)",
                    "",
                    "# Ensure dimensions are even",
                    "if new_width % 2 != 0: new_width += 1",
                    "if new_height % 2 != 0: new_height += 1",
                    "",
                    "# Apply scaling while preserving aspect ratio",
                    "clip = core.resize.Spline36(",
                    "    clip,",
                    "    width=new_width,",
                    "    height=new_height,",
                    f"    format={current_rgb_format},",
                    "    filter_param_a=2",
                    ")",
                    "",
                    f"print(f'[INFO] Scaled to {new_width}x{new_height} maintaining aspect ratio')",
                    "",
                ])

            # For 4K content
            # For 4K content
            if self.input_resolution and max(self.input_resolution) >= 3840:
                logger.info("4K+ content detected, downscaling to 1080p")
                script_content.extend([
                    "source_width = clip.width",
                    "source_height = clip.height",
                    "source_aspect = source_width / source_height",
                    "target_aspect = 16/9",
                    "",
                    "if source_aspect > target_aspect:",
                    "    new_width = 1920",
                    "    new_height = int(1920 / source_aspect + 0.5)",
                    "else:",
                    "    new_height = 1080",
                    "    new_width = int(1080 * source_aspect + 0.5)",
                    "",
                    "# Ensure dimensions are even",
                    "if new_height % 2 != 0: new_height += 1",
                    "if new_width % 2 != 0: new_width += 1",
                    "",
                    "# Use a two-step approach for better text preservation",
                    "# First apply a light sharpening filter to text elements",
                    "clip_sharpened = core.std.Expr(clips=[clip], expr=['x x 0.2 * + 1.2 /']),",
                    "",
                    "# Then use Lanczos downscaling which is better for text",
                    f"clip = core.resize.Lanczos(clip_sharpened, width=new_width, height=new_height, filter_param_a=3, format={current_rgb_format})",
                    "",
                    "# Add padding if required",
                    "pad_left = max(0, (1920 - new_width) // 2)",
                    "pad_right = max(0, 1920 - new_width - pad_left)",
                    "pad_top = max(0, (1080 - new_height) // 2)",
                    "pad_bottom = max(0, 1080 - new_height - pad_top)",
                    "",
                    "if pad_left > 0 or pad_top > 0 or pad_right > 0 or pad_bottom > 0:",
                    "    clip = clip.std.AddBorders(",
                    "        left=pad_left,",
                    "        right=pad_right,",
                    "        top=pad_top,",
                    "        bottom=pad_bottom,",
                    "        color=[0, 0, 0]",
                    "    )",
                    ""
                ])

            tile_width, tile_height = None, None
            if self.enable_manual_tiling:
                if self.manual_tile_size in [1024, 768, 512, 256, 128]:
                    tile_width = tile_height = self.manual_tile_size
                    logger.info(f"Manual tiling enabled with size: {tile_width}x{tile_height}")
                    # Increase overlap at edges to reduce artifacts
                    overlap = [min(32, tile_width // 4), min(32, tile_height // 4)]  # Increased from 16
                else:
                    logging.warning(f"Unsupported manual tile size: {self.manual_tile_size}.")
            else:
                # If not manual tiling, still set a decent overlap
                overlap = [8, 8]  # Increased from default 4

                
            
            
            # Model processing
            num_streams = self.num_workers

            if self.backend == 'dml':
                # DirectML processing
                if tile_width and tile_height:
                    script_content.extend([
                        "upscaled_clip = core.ort.Model(",
                        "    clips=[clip],",
                        f"    network_path=r'{self.engine_path}',",
                        "    provider='DML',",
                        "    builtin=False,",
                        f"    device_id={self.device_id},",
                        f"    num_streams=2,",
                        "    verbosity=0,",
                        "    fp16=True,",
                        f"    tilesize=[{tile_width}, {tile_height}],",
                        f"    overlap={overlap}",
                        #"    batch_size=8,",
                        ")",
                    ])
                else:
                    script_content.extend([
                        "upscaled_clip = core.ort.Model(",
                        "    clips=[clip],",
                        f"    network_path=r'{self.engine_path}',",
                        "    provider='DML',",
                        "    builtin=False,",
                        f"    device_id={self.device_id},",
                        f"    num_streams=2,",
                        "    verbosity=0,",
                        "    fp16=True",
                        #"    batch_size=8,",
                        ")",
                    ])
            else:
                # TensorRT processing (default)
                if tile_width and tile_height:
                    script_content.extend([
                        "upscaled_clip = core.trt.Model(",
                        "    clips=[clip],",
                        f"    engine_path=r'{self.engine_path}',",
                        f"    tilesize=[{tile_width}, {tile_height}],",
                        f"    overlap={overlap},",
                        "    use_cuda_graph=True,",
                        f"    num_streams={num_streams}",
                        ")",
                    ])
                else:
                    script_content.extend([
                        "upscaled_clip = core.trt.Model(",
                        "    clips=[clip],",
                        f"    engine_path=r'{self.engine_path}',",
                        "    use_cuda_graph=True,",
                        f"    num_streams={num_streams}",
                        ")",
                    ])

         
            # Process upscaled result with proper format handling
            script_content.extend([
                "# Convert upscaled_clip from RGBH to RGBS for merge compatibility",
                "if upscaled_clip.format.id == vs.RGBH:",
                "    upscaled_clip = upscaled_clip.resize.Point(format=vs.RGBS)",  # Point to avoid quality loss
                "",
                "# Resize original clip to match upscaled dimensions",
                "clip_resized = clip.resize.Spline36(width=upscaled_clip.width, height=upscaled_clip.height, format=vs.RGBS)",
                "",
                "# Merge clips",
                f"clip = core.std.Merge(clip_resized, upscaled_clip, weight={blend_value})",
            ])
            
            
        if post_processing_settings:
            print("\n[DEBUG] ====== Post-Processing Script Generation ======")
            print(f"[DEBUG] Processing {len(post_processing_settings)} enabled models")
            
            script_content.extend([
                "# Import additional filters",
                "import havsfunc as haf",
                "",
                "clip = core.resize.Spline36(",
                "    clip,",
                f"    format=vs.RGBS)",
            ])
                                   
            # Retrieve GPU information
            gpu_info = self.get_gpu_info_post_processing()
            compute_capability = gpu_info.get('compute_capability', (0, 0))
            vram = gpu_info.get('vram', 0)  # VRAM in MB
            # Clear GPU memory after upscaling
            # Trigger garbage collection to free unused memory
            script_content.extend([
                "# Trigger garbage collection to free unused memory",
                "import gc; gc.collect()",
                ""
            ])
            # Apply post-processing models sequentially
            for model_name, settings in post_processing_settings.items():
                print(f"\n[DEBUG] Processing {model_name}:")
                print(f"  - Settings: {settings}")
                if settings["enabled"]:
                    blend_strength = settings["strength"] / 100.0
                    sanitized_model_name = model_name.lower().replace(" ", "_").replace("-", "_")
                    if sanitized_model_name and sanitized_model_name[0].isdigit():
                        sanitized_model_name = f"model_{sanitized_model_name}"
                    process_type = settings.get("type", "filter")
                    if process_type == "model":
                        model_engine_path = self.get_optional_engine_path_for_model(model_name)
                        if model_engine_path and os.path.exists(model_engine_path):
                            if self.backend == 'dml':
                                print(f"  ✓ ONNX model found for {model_name}: {model_engine_path}")
                                print(f"[INFO] Using DML backend for {model_name}, format: vs.RGBH")
                                
                                # Ensure input clip is in the required format (FP16 for DML)
                                script_content.extend([
                                    f"\n# Apply {model_name} (Model with DML)",
                                    "# Ensure input clip is in FP16 format",
                                    f"{sanitized_model_name}_input_clip = clip",
                                    f"if {sanitized_model_name}_input_clip.format.id != vs.RGBH:",
                                    f"    {sanitized_model_name}_input_clip = {sanitized_model_name}_input_clip.resize.Spline36(format=vs.RGBH)",
                                    "",
                                    "# Process with ORT (ONNX Runtime)",
                                    f"{sanitized_model_name}_clip = core.ort.Model(",
                                    f"    clips=[{sanitized_model_name}_input_clip],",
                                    f"    network_path=r'{model_engine_path}',",
                                    f"    provider='DML',",
                                    "    builtin=False,",
                                    f"    device_id={self.device_id},",
                                    "    num_streams=3,",
                                    "    verbosity=0,",
                                    "    fp16=True",
                                    ")",
                                    "",
                                ])
                            else:
                                # TensorRT path
                                print(f"  ✓ Engine file found for {model_name}: {model_engine_path}")
                                using_fp16 = '_fp16' in model_engine_path.lower()
                                rgb_format = "vs.RGBH" if using_fp16 else "vs.RGBS"
                                print(f"[INFO] Using {'FP16' if using_fp16 else 'FP32'} engine for {model_name}, format: {rgb_format}")

                                # Get input resolution
                                input_resolution = settings.get("input_resolution", (1920, 1080))
                                width, height = input_resolution

                                # Set default tiling parameters
                                tile_width, tile_height = None, None
                                overlap = [0, 0]  # Default overlap for no tiling

                                # Enable tiling only for resolutions > 1920x1080
                                if max(width, height) > 3840:
                                    if compute_capability >= (8, 6) and vram >= 24000:  # High-end GPU
                                        tile_width, tile_height = 1024, 1024
                                        overlap = [16, 16]
                                    elif compute_capability >= (7, 0) and vram >= 8000:  # Mid-range GPU
                                        tile_width, tile_height = 768, 768
                                        overlap = [8, 8]
                                    else:  # Low-end GPU
                                        tile_width, tile_height = 512, 512
                                        overlap = [8, 8]

                                if tile_width and tile_height:
                                    print(f"[INFO] Tiling enabled: {tile_width}x{tile_height} with overlap {overlap}")
                                else:
                                    print(f"[INFO] Tiling disabled for resolution {width}x{height}")

                                # Ensure input clip is in the required format
                                script_content.extend([
                                    f"\n# Apply {model_name} (Model with TensorRT)",
                                    "# Ensure input clip is in the required format",
                                    f"{sanitized_model_name}_input_clip = clip",
                                    f"if {sanitized_model_name}_input_clip.format.id != {rgb_format}:",
                                    f"    {sanitized_model_name}_input_clip = {sanitized_model_name}_input_clip.resize.Spline36(format={rgb_format})",
                                    "",
                                ])

                                # Process with tiling if applicable
                                if tile_width and tile_height:
                                    script_content.extend([
                                        "# Process with tiling",
                                        f"{sanitized_model_name}_clip = core.trt.Model(",
                                        f"    clips=[{sanitized_model_name}_input_clip],",
                                        f"    engine_path=r'{model_engine_path}',",
                                        f"    device_id={self.device_id},",
                                        f"    tilesize=[{tile_width}, {tile_height}],",
                                        f"    overlap={overlap},",
                                        f"    num_streams=2,",
                                        f"    verbosity=2",
                                        ")",
                                        "",
                                    ])
                                else:
                                    script_content.extend([
                                        "# Process without tiling",
                                        f"{sanitized_model_name}_clip = core.trt.Model(",
                                        f"    clips=[{sanitized_model_name}_input_clip],",
                                        f"    engine_path=r'{model_engine_path}',",
                                        f"    device_id={self.device_id},",
                                        f"    num_streams=2,",
                                        f"    verbosity=2",
                                        ")",
                                        "",
                                    ])

                            # Ensure the processed clip matches the original clip's format and dimensions
                            matrix_s_param = f"matrix_s='{matrix_s}'" if model_name == "Overlay Branding" else ""

                            script_content.extend([
                                "# Ensure matching formats and dimensions for merging",
                                # First ensure the clip is in RGBS format
                                "if clip.format.id != vs.RGBS:",
                                "    clip = clip.resize.Point(format=vs.RGBS)",
                                "",
                                # Then ensure the processed clip is in RGBS format
                                f"if {sanitized_model_name}_clip.format.id != vs.RGBS:",
                                f"    {sanitized_model_name}_clip = {sanitized_model_name}_clip.resize.Point(format=vs.RGBS{', ' + matrix_s_param if matrix_s_param else ''})",
                                "",
                                # Handle dimensions
                                f"if {sanitized_model_name}_clip.width != clip.width or {sanitized_model_name}_clip.height != clip.height:",
                                f"    {sanitized_model_name}_clip = {sanitized_model_name}_clip.resize.Point(width=clip.width, height=clip.height{', ' + matrix_s_param if matrix_s_param else ''})",
                                "",
                                "# Merge with original",
                                f"clip = core.std.Merge(clip, {sanitized_model_name}_clip, weight={blend_strength})",
                                "",
                                "# Trigger garbage collection to free unused memory",
                                "import gc; gc.collect()",
                                ""
                            ])
                            print(f"  ✓ Added model {model_name} to script")

                    # Handle filter-based processors
                    else:
                        
                        if model_name == "Normal Deband":
                            script_content.extend([
                                f"\n# Apply {model_name}",
                                f"deband_input = clip.resize.Bicubic(format=vs.YUV444P16, matrix_s='{matrix_s}')",
                                "deband_clip = core.f3kdb.Deband(",
                                "    deband_input,",
                                "    range=30,",
                                "    y=64,",
                                "    cb=48, cr=48,",
                                "    grainy=24,",
                                "    grainc=12,",
                                "    dynamic_grain=True,",
                                "    sample_mode=2",  # Changed from 4 to 2
                                ")",
                                f"deband_clip = deband_clip.resize.Bicubic(format=vs.RGBS, matrix_in_s='{matrix_s}')",
                                f"clip = core.std.Merge(clip, deband_clip, weight={blend_strength})",
                                "import gc; gc.collect()",
                                ""
                            ])
                        elif model_name == "High Quality Grain":
                            continue
                            
                        elif model_name == "GradFun3 Deband + Grain":
                           script_content.extend([
                               f"\n# Apply {model_name}",
                               f"deband_input = clip.resize.Bicubic(format=vs.YUV420P16, matrix_s='{matrix_s}')",
                               "deband_clip = core.neo_f3kdb.Deband(",
                               "    deband_input,",
                               "    range=24,",
                               "    y=48,",
                               "    cb=48, cr=48,",  
                               "    grainy=22,",
                               "    sample_mode=2,",
                               "    dynamic_grain=True,"
                               "    keep_tv_range=True",
                               ")",
                               "deband_clip = core.grain.Add(deband_clip, var=4, uvar=2)",
                               f"deband_clip = deband_clip.resize.Bicubic(format=vs.RGBS, matrix_in_s='{matrix_s}')",
                               f"clip = core.std.Merge(clip, deband_clip, weight={blend_strength})",
                               "import gc; gc.collect()",
                               ""
                           ])
                        elif model_name == "Tekno3D Labs HQ Temporal Spatial Denoise":
                          
                            h_strength = 7.5
                            script_content.extend([
                                f"\n# Apply {model_name}",
                                "# Stage 1: Proper Format Conversion",
                                f"{sanitized_model_name}_input = core.resize.Bicubic(",
                                "    clip,",
                                "    format=vs.YUV444PS,",
                                #f"    matrix_in_s='{matrix_s}',",
                                f"    matrix_s='{matrix_s}',",
                                "    dither_type='error_diffusion'",
                                ")",
                                "",
                                "# Stage 2: Temporal Denoising with NLMeans",
                                "# First Pass - Temporal NLMeans for both Luma and Chroma",
                                f"{sanitized_model_name}_temporal = core.nlm_cuda.NLMeans(",
                                f"    {sanitized_model_name}_input,",  # Changed from _deint to _input
                                f"    d=1,",
                                f"    a=2,",
                                f"    s=4,",
                                f"    h={h_strength},",
                                f"    channels='AUTO',",
                                f"    wmode=1,",
                                f"    wref=1.0,",
                                f"    device_id=0,",
                                f"    num_streams=2",
                                ")",
                                "",
                                "# Second Pass - Spatial BM3D for remaining noise",
                                f"{sanitized_model_name}_spatial = core.bm3dcuda.BM3D(",
                                f"    {sanitized_model_name}_temporal,",
                                "    sigma=[4.0, 3.0, 3.0],  # reduced sigma since we already did temporal",
                                f"    ref={sanitized_model_name}_temporal,",
                                "    block_step=2,",
                                "    bm_range=16,",
                                "    ps_num=2,",
                                "    chroma=False,",
                                "    device_id=0",
                                ")",
                                "",
                                "# Convert back for final output",
                                f"{sanitized_model_name}_final = core.resize.Bicubic(",
                                f"    {sanitized_model_name}_spatial,",
                                "    format=vs.YUV420P10,",
                                f"    matrix_s='{matrix_s}',",
                                "    dither_type='error_diffusion'",
                                ")",
                                "",
                                "# Convert to RGBS for merge",
                                f"{sanitized_model_name}_clip = {sanitized_model_name}_final.resize.Bicubic(",
                                "    format=vs.RGBS,",
                                f"    matrix_in_s='{matrix_s}'",
                                ")",
                                "",
                                "# Merge with original",
                                f"clip = core.std.Merge(clip, {sanitized_model_name}_clip, weight={blend_strength})",
                                "",
                                "# Memory cleanup",
                                f"del {sanitized_model_name}_input",  # Removed references to _deint and _mask
                                f"del {sanitized_model_name}_temporal, {sanitized_model_name}_spatial, {sanitized_model_name}_final, {sanitized_model_name}_clip",
                                "gc.collect()",
                                ""
                            ])
                            
                        elif model_name == "Tekno3D Labs Ultra HQ Deband":
                            # Set grain values based on HDR status
                            neo_grain = 16 if self.is_hdr else 24
                            neo_grainc = 16 if self.is_hdr else 24
                            
                            script_content.extend([
                                f"\n# Apply {model_name}",
                                # Convert to float for BM3D
                                f"denoise_input = clip.resize.Spline36(format=vs.YUV444PS, matrix_s='{matrix_s}')",
                                # First pass BM3D (basic)
                                "basic = core.bm3dcuda.BM3D(",
                                "    denoise_input,",
                                "    sigma=[2.0, 2.0, 2.0],",      # Lower sigma for more detail retention
                                "    block_step=4,",                # Lower value reduces blocking artifacts
                                "    bm_range=16,",                # Wider search range for better matches
                                "    radius=0,",                   # Temporal radius for better motion handling
                                "    ps_num=2,",                   # Default as recommended in docs
                                "    ps_range=8,",                 # Increased patch search range
                                "    fast=False",                  # Quality over speed
                                ")",
                                # Second pass BM3D (final) with same high quality settings
                                "final = core.bm3dcuda.BM3D(",
                                "    denoise_input,",
                                "    ref=basic,",                  # Use first pass as reference
                                "    sigma=[2.0, 2.0, 2.0],",      # Match first pass
                                "    block_step=4,",
                                "    bm_range=16,",
                                "    radius=0,",
                                "    ps_range=8,",
                                "    fast=False",
                                ")",
                                # Convert to 16-bit for debanding
                                f"deband_input = final.resize.Spline36(format=vs.YUV420P16, width=clip.width, height=clip.height, matrix_s='{matrix_s}')",
                             
                                # Your precise debanding settings
                                "gradfun_deband = core.neo_f3kdb.Deband(",
                                "    deband_input,",
                                "    range=31,",
                                "    y=87,",
                                "    cb=87, cr=87,",
                                f"    grainy={neo_grain},",
                                f"    grainc={neo_grainc},",
                                "    dither_algo=3,",
                                "    sample_mode=5,",
                                "    dynamic_grain=True,",
                                "    keep_tv_range=True",
                                ")",
                                # Add adaptive grain
                                "luma_mask = core.std.ShufflePlanes(gradfun_deband, 0, vs.GRAY)",
                                "dark_mask = core.std.Expr(luma_mask, 'x 0.25 < 1 0 ?')",
                                "grain_light = core.grain.Add(gradfun_deband, var=1.5, uvar=0.8)",
                                "grain_heavy = core.grain.Add(gradfun_deband, var=3.0, uvar=1.5)",
                                "grain_adapt = core.std.MaskedMerge(grain_light, grain_heavy, dark_mask)",
                                # Convert to RGB for final merge
                                f"grain_adapt = grain_adapt.resize.Bicubic(format=vs.RGBS, matrix_in_s='{matrix_s}')",
                                f"clip = core.std.Merge(clip, grain_adapt, weight={blend_strength})",
                                "import gc; gc.collect()",
                                ""
                            ])
                        elif model_name == "Tekno3D Labs HQ Denoise":
                          
                            h_strength = 7.5
                            script_content.extend([
                                f"\n# Apply {model_name}",
                                "# Stage 1: Proper Format Conversion",
                                f"{sanitized_model_name}_input = core.resize.Bicubic(",
                                "    clip,",
                                "    format=vs.YUV444PS,",
                                #f"    matrix_in_s='{matrix_s}',",
                                f"    matrix_s='{matrix_s}',",
                                "    dither_type='error_diffusion'",
                                ")",
                                "",
                                "# Stage 2: Temporal Denoising with NLMeans",
                                "# First Pass - Temporal NLMeans for both Luma and Chroma",
                                f"{sanitized_model_name}_temporal = core.nlm_cuda.NLMeans(",
                                f"    {sanitized_model_name}_input,",  # Changed from _deint to _input
                                f"    d=1,",
                                f"    a=2,",
                                f"    s=4,",
                                f"    h={h_strength},",
                                f"    channels='AUTO',",
                                f"    wmode=1,",
                                f"    wref=1.0,",
                                f"    device_id=0,",
                                f"    num_streams=4",
                                ")",
                                "",
                                "# Second Pass - Spatial BM3D for remaining noise",
                                f"{sanitized_model_name}_spatial = core.bm3dcuda.BM3D(",
                                f"    {sanitized_model_name}_temporal,",
                                "    sigma=[4.0, 3.0, 3.0],  # reduced sigma since we already did temporal",
                                f"    ref={sanitized_model_name}_temporal,",
                                "    block_step=2,",
                                "    bm_range=16,",
                                "    ps_num=2,",
                                "    chroma=False,",
                                "    device_id=0",
                                ")",
                                "",
                                "# Convert back for final output",
                                f"{sanitized_model_name}_final = core.resize.Bicubic(",
                                f"    {sanitized_model_name}_spatial,",
                                "    format=vs.YUV420P10,",
                                f"    matrix_s='{matrix_s}',",
                                "    dither_type='error_diffusion'",
                                ")",
                                "",
                                "# Convert to RGBS for merge",
                                f"{sanitized_model_name}_clip = {sanitized_model_name}_final.resize.Bicubic(",
                                "    format=vs.RGBS,",
                                f"    matrix_in_s='{matrix_s}'",
                                ")",
                                "",
                                "# Merge with original",
                                f"clip = core.std.Merge(clip, {sanitized_model_name}_clip, weight={blend_strength})",
                                "",
                                "# Memory cleanup",
                                f"del {sanitized_model_name}_input",  # Removed references to _deint and _mask
                                f"del {sanitized_model_name}_temporal, {sanitized_model_name}_spatial, {sanitized_model_name}_final, {sanitized_model_name}_clip",
                                "gc.collect()",
                                ""
                            ])
                                                    
                        elif model_name == "MCDegrainSharp":
                            frames = 2
                            bblur = 0.3
                            csharp = 0.3
                            thsad = 400
                            
                            script_content.extend([
                                f"\n# Apply {model_name}",
                                "# Convert to compatible format",
                                f"{sanitized_model_name}_input = core.resize.Bicubic(",
                                "    clip,",
                                "    format=vs.YUV420P16,",
                                f"    matrix_s='{matrix_s}'",
                                ")",
                                "",
                                "# Helper function for sharpening",
                                "def _sharpen(clip, strength, planes):",
                                "    blur = core.tcanny.TCanny(clip, sigma=strength, mode=-1, planes=planes)",
                                "    return core.std.Expr([clip, blur], 'x x + y -')",
                                "",
                                "# Main processing",
                                "blksize = 16 if clip.width > 960 else 8",
                                f"bblur = (({bblur} * 2.83) / 1.58)",
                                f"csharp = (({csharp} * 2.83) / 1.0)",
                                "",
                                "# Set planes",
                                "planes = [0, 1, 2]  # plane=4 for all planes",
                                "",
                                "# Initial processing",
                                f"c2 = core.tcanny.TCanny({sanitized_model_name}_input, sigma=bblur, mode=-1, planes=planes)",
                                "",
                                "# Motion estimation setup",
                                "super_a = core.mv.Super(c2, pel=2, sharp=1)",
                                f"super_rend = core.mv.Super(_sharpen({sanitized_model_name}_input, csharp, planes=planes),",
                                "                          pel=2, sharp=1, levels=1)",
                                "",
                                "# Motion vectors analysis",
                                "mvbw3 = core.mv.Analyse(super_a, isb=True, delta=3,",
                                "                       overlap=blksize//2, blksize=blksize)",
                                "mvbw2 = core.mv.Analyse(super_a, isb=True, delta=2,",
                                "                       overlap=blksize//2, blksize=blksize)",
                                "mvbw1 = core.mv.Analyse(super_a, isb=True, delta=1,",
                                "                       overlap=blksize//2, blksize=blksize)",
                                "mvfw1 = core.mv.Analyse(super_a, isb=False, delta=1,",
                                "                       overlap=blksize//2, blksize=blksize)",
                                "mvfw2 = core.mv.Analyse(super_a, isb=False, delta=2,",
                                "                       overlap=blksize//2, blksize=blksize)",
                                "mvfw3 = core.mv.Analyse(super_a, isb=False, delta=3,",
                                "                       overlap=blksize//2, blksize=blksize)",
                                "",
                                "# Apply motion-compensated denoising",
                                f"{sanitized_model_name}_denoised = core.mv.Degrain2(clip=c2, super=super_rend,",
                                "    mvbw=mvbw1, mvfw=mvfw1,",
                                "    mvbw2=mvbw2, mvfw2=mvfw2,",
                                f"    thsad={thsad}, plane=4)",
                                "",
                                "# Convert back to original format",
                                f"{sanitized_model_name}_output = core.resize.Bicubic(",
                                f"    {sanitized_model_name}_denoised,",
                                "    format=clip.format,",
                                f"    matrix_in_s='{matrix_s}',",
                                "    dither_type='error_diffusion'",
                                ")",
                                "",
                                "# Final merge",
                                f"clip = core.std.Merge(clip, {sanitized_model_name}_output, weight={blend_strength})",
                                "",
                                "# Cleanup",
                                f"del {sanitized_model_name}_input, c2, super_a, super_rend, {sanitized_model_name}_denoised, {sanitized_model_name}_output",
                                "gc.collect()",
                                ""
                            ])
                        
                        elif model_name == "KNL Denoise":
                            h_strength = 11.0
                            script_content.extend([
                                f"\n# Apply {model_name}",
                                f"{sanitized_model_name}_clip = core.nlm_cuda.NLMeans(",
                                f"    clip=clip,",
                                f"    d=1,",
                                f"    a=2,",
                                f"    s=4,",
                                f"    h={h_strength},",
                                f"    channels='AUTO',",
                                f"    wmode=0,",
                                f"    wref=1.0,",
                                f"    device_id=0,",
                                f"    num_streams=2",
                                f")",
                                f"clip = core.std.Merge(clip, {sanitized_model_name}_clip, weight={blend_strength})",
                                "",
                                "# Trigger garbage collection to free unused memory",
                                "import gc; gc.collect()",
                                ""
                            ])
                            
                            
                        elif model_name == "Advanced Sharpen FAST":
                            sigma = 11.0    # Strong noise threshold for sharpening
                            bt = -1        # Sharpening mode
                            sharpen = 2.0   # Strong sharpening
                            smin = 0.01    # Minimum limit
                            smax = 12.0    # Maximum sharpening limit
                            hr = 1.0       # Halo radius
                            ht = 6.0       # Halo threshold
                            
                            script_content.extend([
                                "\n# Apply Advanced Sharpen with FFT3D",
                                "# Convert to YUV for processing",
                                f"yuv_clip = core.resize.Bicubic(clip, format=vs.YUV420P16, matrix_s='{matrix_s}')",
                                
                                # Apply FFT3D on all planes
                                "fft3d_filtered_clip = core.neo_fft3d.FFT3D(",
                                "    clip=yuv_clip,",
                                f"    sigma={sigma},",
                                f"    bt={bt},",
                                f"    sharpen={sharpen},",
                                f"    smin={smin},",
                                f"    smax={smax},",
                                f"    hr={hr},",
                                f"    ht={ht},",
                                "     planes=[0],",
                                "    bw=32, bh=32,",
                                "    ow=16, oh=16,",
                                ")",
                                
                                "# Convert back to RGBS for merging",
                                f"sharp_rgbs = core.resize.Bicubic(fft3d_filtered_clip, format=vs.RGBS,matrix_in_s='{matrix_s}')",
                                
                                # Simple merge with blend strength
                                f"clip = core.std.Merge(clip, sharp_rgbs, weight={blend_strength})",
                                ""
                            ])
                        
                        elif model_name == "Advanced Sharpen HQ":
                            sigma = 12.0    # Strong noise threshold for sharpening
                            bt = -1        # Sharpening mode
                            sharpen = 2.0   # Strong sharpening
                            smin = 0.01    # Minimum limit
                            smax = 12.0    # Maximum sharpening limit
                            hr = 1.2       # Halo radius
                            ht = 6.0       # Halo threshold
                            
                            script_content.extend([
                                "\n# Apply Advanced Sharpen with FFT3D",
                                "# Convert to YUV for processing",
                                f"yuv_clip = core.resize.Bicubic(clip, format=vs.YUV420P16, matrix_s='{matrix_s}')",
                                
                                # Apply FFT3D on all planes
                                "fft3d_filtered_clip = core.neo_fft3d.FFT3D(",
                                "    clip=yuv_clip,",
                                f"    sigma={sigma},",
                                f"    bt={bt},",
                                f"    sharpen={sharpen},",
                                f"    smin={smin},",
                                f"    smax={smax},",
                                f"    hr={hr},",
                                f"    ht={ht},",
                                "    bw=48, bh=48,",
                                "    ow=16, oh=16,",
                                ")",
                                
                                "# Convert back to RGBS for merging",
                                f"sharp_rgbs = core.resize.Bicubic(fft3d_filtered_clip, format=vs.RGBS,matrix_in_s='{matrix_s}')",
                                
                                # Simple merge with blend strength
                                f"clip = core.std.Merge(clip, sharp_rgbs, weight={blend_strength})",
                                ""
                            ])


                        elif model_name == "Tekno3D Labs Denoise MEDIUM":
                            script_content.extend([
                                f"\n# Apply {model_name}",
                                "input_format = clip.format",
                                "",
                                f"{sanitized_model_name}_input = core.resize.Bicubic(",
                                "    clip,",
                                "    format=vs.YUV420P16,",
                                f"    matrix_s='{matrix_s}'",
                                ")",
                                "",
                                f"{sanitized_model_name}_processed = core.nlm_cuda.NLMeans(",
                                f"    {sanitized_model_name}_input,",
                                "    d=1,",
                                "    a=2,",
                                "    s=4,",
                                "    h=1.2,",
                                "    channels='AUTO',",
                                "    wmode=0,",
                                "    device_id=0",
                                ")",
                                "",
                                f"{sanitized_model_name}_output = core.resize.Bicubic(",
                                f"    {sanitized_model_name}_processed,",
                                "    format=input_format,",
                                f"    matrix_in_s='{matrix_s}',",
                                "    dither_type='error_diffusion'",
                                ")",
                                "",
                                f"clip = core.std.Merge(clip, {sanitized_model_name}_output, weight=0.75)",
                                "",
                                f"del {sanitized_model_name}_input, {sanitized_model_name}_processed, {sanitized_model_name}_output",
                                "gc.collect()"
                            ])
                        elif model_name == "Tekno3D Labs Denoise HIGH":
                            script_content.extend([
                                f"\n# Apply {model_name}",
                                "orig_format = clip.format",
                                "",
                                f"{sanitized_model_name}_input = core.resize.Bicubic(",
                                "    clip,",
                                "    format=vs.YUV420P16,",
                                f"    matrix_s='{matrix_s}'",
                                ")",
                                "",
                                f"{sanitized_model_name}_processed = core.nlm_cuda.NLMeans(",
                                f"    {sanitized_model_name}_input,",
                                "    d=1,",
                                "    a=2,",
                                "    s=4,",
                                "    h=1.8,",
                                "    channels='AUTO',",
                                "    wmode=0,",
                                "    device_id=0",
                                ")",
                                "",
                                f"{sanitized_model_name}_sharp = core.bilateral.Bilateral(",
                                f"    input={sanitized_model_name}_processed,",
                                "    sigmaS=1.5,",
                                "    sigmaR=0.015,",
                                "    planes=[0,1,2]",
                                ")",
                                "",
                                f"{sanitized_model_name}_output = core.resize.Bicubic(",
                                f"    {sanitized_model_name}_sharp,",
                                "    format=orig_format,",
                                f"    matrix_in_s='{matrix_s}',",
                                "    dither_type='error_diffusion'",
                                ")",
                                "",
                                f"clip = core.std.Merge(clip, {sanitized_model_name}_output, weight={blend_strength})",
                                "",
                                f"del {sanitized_model_name}_input, {sanitized_model_name}_processed, {sanitized_model_name}_sharp, {sanitized_model_name}_output",
                                "gc.collect()"
                            ])
                        
                        elif model_name == "Deinterlace HQ":
                            script_content.extend([
                                f"\n# Apply {model_name}",
                                "# Convert to supported format while preserving colorspace",
                                "deinterlaced = core.resize.Bicubic(",
                                "    clip,",
                                "    format=vs.YUV420P16,",
                                f"    matrix_s='{matrix_s}'",
                                ")",
                                "",
                                "# GPU-accelerated deinterlacing with NNEDI3CL",
                                "deinterlaced = core.nnedi3cl.NNEDI3CL(",
                                "    deinterlaced,",
                                "    field=0,           # Process top field first (0=top, 1=bottom)",
                                "    dh=False,          # Don't double height to prevent slow motion",
                                "    nsize=0,           # 8x6 neighborhood size",
                                "    nns=4,             # Number of neurons",
                                "    qual=2,            # Quality level",
                                "    pscrn=1,          # Prescreener for speed optimization",
                                "    device=0,         # GPU device ID (usually 0 for primary GPU)",
                                "    list_device=False # Don't list available devices",
                                ")",
                                "",
                                "# Convert back to RGB format",
                                "deinterlaced = core.resize.Bicubic(",
                                "    deinterlaced,",
                                "    format=vs.RGBS,",
                                f"    matrix_in_s='{matrix_s}'",
                                ")",
                                "",
                                f"# Final blend with original for natural look",
                                f"clip = core.std.Merge(clip, deinterlaced, weight={blend_strength})",
                                "",
                                "# Memory cleanup",
                                "del deinterlaced",
                                "gc.collect()",
                                ""
                            ])

                        

                        # In your script generation:
                        if "QTGMC Deinterlace" in post_processing_settings:
                            if post_processing_settings.get("QTGMC Deinterlace") is not None:
                                model_name = "QTGMC Deinterlace"

                                if model_name == "QTGMC Deinterlace":
                                    qtgmc_settings = post_processing_settings.get("QTGMC Deinterlace", {})
                                    preset = qtgmc_settings.get("preset", "Slower")
                                    field_order = qtgmc_settings.get("field_order", "Auto Detect")
                                    blend_strength = min(1.0, qtgmc_settings.get("strength", 100) / 100.0)

                                    # Get base settings
                                    settings = self.get_qtgmc_settings(preset)
                                    
                                    # Field order handling - TFF must always be set
                                    # First try to detect field order using VSEdit's field order detection
                                    try:
                                        field_props = core.std.PlaneStats(clip_for_deinterlace)
                                        is_tff = field_props.get_frame(0).props._FieldBased == 2  # 2 for TFF, 1 for BFF
                                    except:
                                        # Default to TFF if detection fails
                                        is_tff = True

                                    if field_order == "Auto Detect":
                                        settings["TFF"] = is_tff  # Use detected or default value
                                    elif "Top" in field_order:
                                        settings["TFF"] = True
                                    elif "Bottom" in field_order:
                                        settings["TFF"] = False
                                    else:
                                        settings["TFF"] = is_tff  # Fallback to detected/default

                                    script_content.extend([
                                        "# Import required libraries",
                                        "import havsfunc as haf",
                                        "import gc",
                                        "",
                                        "# Pre-process clip to ensure proper field handling",
                                        "clip_for_deinterlace = core.resize.Bicubic(",
                                        "    clip,",
                                        "    format=vs.YUV420P16,",
                                        f"    matrix_s='{matrix_s}',",
                                        "    dither_type='none'",
                                        ")",
                                        "",
                                        "# Apply QTGMC deinterlacing with field-adaptive settings",
                                        "deinterlaced = haf.QTGMC(",
                                        "    clip_for_deinterlace,",
                                        f"    Preset={settings['Preset']},",
                                        f"    TFF={settings['TFF']},",  # TFF is now always set
                                        f"    SourceMatch={settings['SourceMatch']},",
                                        f"    Lossless={settings['Lossless']},",
                                        f"    MatchPreset={settings['MatchPreset']},",
                                        f"    SubPel={settings['SubPel']},",
                                        f"    BlockSize={settings['BlockSize']},",
                                        f"    Overlap={settings['Overlap']},",
                                        f"    Search={settings['Search']},",
                                        f"    ChromaMotion={settings['ChromaMotion']},",
                                        f"    TrueMotion={settings['TrueMotion']},",
                                        f"    FPSDivisor={settings['FPSDivisor']},",
                                        "    opencl=True",
                                        ")",
                                        "",
                                        "# Convert back while preserving deinterlacing",
                                        "deinterlaced = core.resize.Bicubic(",
                                        "    deinterlaced,",
                                        "    format=clip.format,",
                                        f"    matrix_in_s='{matrix_s}'",
                                        ")",
                                        "",
                                        "# Blend with original",
                                        "clip = core.std.Merge(",
                                        "    clip,",
                                        "    deinterlaced,",
                                        f"    weight=[{blend_strength}]",
                                        ")",
                                        "",
                                        "# Memory cleanup",
                                        "del deinterlaced",
                                        "gc.collect()",
                                        ""
                                    ])
                        elif model_name == "Deblock":
                            quant_value = 60
                            script_content.extend([
                                f"\n# Apply {model_name}",
                                "# Convert to float for better precision",
                                "input_float = core.resize.Bicubic(",
                                "    clip,",
                                "    format=vs.RGBS",
                                ")",
                                "",
                                "# Create detail mask to protect fine details",
                                "detail_mask = core.tcanny.TCanny(",
                                "    input_float,",
                                "    sigma=1.2,",
                                "    mode=0,",
                                "    op=1",
                                ").std.Maximum().std.Inflate()",
                                "",
                                "# Strong deblock pass",
                                f"deblocked_clip = core.deblock.Deblock(",
                                "    input_float,",
                                f"    quant={quant_value},",
                                "    aoffset=3,     # Stronger edge detection",
                                "    boffset=3      # Stronger block removal",
                                ")",
                                "",
                                "# Second pass with lower strength for smoother results",
                                "deblocked_clip2 = core.deblock.Deblock(",
                                "    deblocked_clip,",
                                "    quant=30,",
                                "    aoffset=2,",
                                "    boffset=2",
                                ")",
                                "",
                                "# Merge with detail mask protection",
                                "merged_clip = core.std.MaskedMerge(",
                                "    deblocked_clip2,",
                                "    input_float,",
                                "    detail_mask",
                                ")",
                                "",
                                "# Final blend with original",
                                f"clip = core.std.Merge(clip, merged_clip, weight={blend_strength})",
                                "",
                                "# Memory cleanup",
                                "del input_float, detail_mask, deblocked_clip, deblocked_clip2, merged_clip",
                                "gc.collect()",
                                ""
                            ])

                        elif model_name == "Advanced Film Grain":
                            script_content.extend([
                                f"\n# Apply {model_name}",
                                f"clip_in = clip",

                                "# Store original format",
                                f"original_format = clip_in.format",

                                "# Extract luma (Y) plane for grain processing",
                                f"y_plane = core.std.ShufflePlanes(clip_in, planes=0, colorfamily=vs.GRAY)",

                                f"grain_added_clip = core.fgrain_cuda.Add(",
                                f"    clip=y_plane,",
                                f"    num_iterations=800,",
                                f"    grain_radius_mean=0.1,",
                                f"    grain_radius_std=0.0,",
                                f"    sigma=0.8,",
                                f"    seed=random.randint(0, 1000000)",  # Use a random seed for dynamic grain
                                f")",

                                "# Combine with original clip",
                                f"if original_format.num_planes > 1:",
                                f"    # Get the original U and V planes if they exist",
                                f"    u_plane = core.std.ShufflePlanes(clips=clip_in, planes=1, colorfamily=vs.GRAY)",
                                f"    v_plane = core.std.ShufflePlanes(clips=clip_in, planes=2, colorfamily=vs.GRAY)",
                                f"    # Merge the new Y plane with the original U and V planes",
                                f"    clip = core.std.ShufflePlanes(clips=[grain_added_clip, u_plane, v_plane], planes=[0, 0, 0], colorfamily=original_format.color_family)",
                                f"else:",
                                f"    # If the original format was already grayscale, then the clip is ready",
                                f"    clip = grain_added_clip",

                                "# Convert to original format if necessary",
                                f"if clip.format != original_format:",
                                f"    clip = core.resize.Bicubic(clip, format=original_format)",

                                "",
                                "# Trigger garbage collection to free unused memory",
                                "import gc; gc.collect()",
                                ""
                            ])


                            
                        elif model_name == "Film Grain":
                            continue
                            
                        elif model_name == "Overlay Branding":
                            script_content.extend([
                                f"\n# Apply {model_name}",
                                f"overlay_clip = core.lsmas.LWLibavSource(source=r'{vesai_path}')",
                                
                                # Resize both clips to output dimensions
                                f"main_clip = core.resize.Bicubic(clip, width=clip.width, height=clip.height, format=vs.RGBS)",
                                f"overlay_clip = core.resize.Bicubic(overlay_clip, width=clip.width, height=clip.height, format=vs.RGBS)",
                                
                                f"alpha = core.std.ShufflePlanes(clips=overlay_clip, planes=0, colorfamily=vs.GRAY)",
                                f"clip = core.std.MaskedMerge(main_clip, overlay_clip, alpha)",
                                "import gc; gc.collect()",
                                ""
                            ])
                            
                       

                            
        print("[DEBUG] =============================================\n")

        # This line needs to be properly indented to be inside the scope where 'clip' is defined
        if not self.final_resolution:
            # Convert to a high-quality intermediate format
            script_content.extend([
                "# Convert to high-quality YUV444P16 format for better processing",
                "clip = core.resize.Bicubic(",
                "    clip,",
                "    format=vs.YUV444P16,",  # Higher quality intermediate format
                f"    matrix_s='{matrix_s}'",
                ")",
                ""
            ])

        if self.final_resolution:
            width, height = self.final_resolution
            matrix_s = self.get_vapoursynth_matrix(self.colorspace)
            script_content.extend([
                "# Calculate source and target aspect ratios",
                "source_width = clip.width",
                "source_height = clip.height",
                "",
                "# Get SAR from source properties",
                "sar_num = clip.get_frame(0).props.get('_SARNum', 1)",
                "sar_den = clip.get_frame(0).props.get('_SARDen', 1)",
                "sar = sar_num / sar_den",
                "",
                "# Define common SD resolution configurations for aspect ratio correction",
                "sd_configs = {",
                "    # PAL DVD/SD",
                "    (720, 576): {",
                "        '16:9': 16/9,  # PAL Anamorphic Widescreen (fixed ratio)",
                "        '4:3': 12/12,   # PAL Standard",
                "    },",
                "    # NTSC DVD/SD",
                "    (720, 480): {",
                "        '16:9': 40/33,  # NTSC Anamorphic Widescreen",
                "        '4:3': 10/11,   # NTSC Standard",
                "    },",
                "    # PAL Digital SD",
                "    (768, 576): {",
                "        '16:9': 64/45,  # Widescreen",
                "        '4:3': 16/15,   # Standard",
                "    },",
                "    # NTSC Digital SD",
                "    (640, 480): {",
                "        '16:9': 32/27,  # Widescreen",
                "        '4:3': 1.0,     # Standard (square pixels)",
                "    },",
                "    # DV/DVCAM",
                "    (720, 486): {",
                "        '16:9': 40/33,  # Widescreen",
                "        '4:3': 10/11,   # Standard",
                "    },",
                "}",
                "",
                "# Resolution key for lookup",
                "resolution_key = (source_width, source_height)",
                "",
                "# Check if we have already fixed the aspect ratio in a previous step",
                "already_fixed = hasattr(clip, 'aspect_ratio_fixed') if hasattr(clip, 'hasattr') else False",
                "",
                "# Apply aspect ratio correction for SD content if not already fixed",
                "if not already_fixed:",
                "    # For PAL DVD (720x576), force exact 16:9",
                "    if resolution_key == (720, 576):",
                "        display_width = int(source_height * (16/9) + 0.5)",
                "        if display_width % 2 != 0:",
                "            display_width += 1",
                "        print(f'Applying PAL DVD aspect ratio correction: {source_width}x{source_height} -> {display_width}x{source_height}')",
                "        clip = core.resize.Spline36(clip, width=display_width, height=source_height, format=clip.format)",
                "        # Mark as fixed",
                "        if hasattr(clip, 'set_prop'):",
                "            clip = clip.set_prop('_AspectRatioFixed', 1)",
                "        source_width = display_width",
                "    elif sar != 1:",
                "        # Use SAR from source",
                "        display_width = int(source_width * sar + 0.5)",
                "        if display_width % 2 != 0:",
                "            display_width += 1",
                "        print(f'Applying SAR correction: {source_width}x{source_height} -> {display_width}x{source_height} (SAR: {sar})')",
                "        clip = core.resize.Spline36(clip, width=display_width, height=source_height, format=clip.format)",
                "        # Mark as fixed",
                "        if hasattr(clip, 'set_prop'):",
                "            clip = clip.set_prop('_AspectRatioFixed', 1)",
                "        source_width = display_width",
                "    elif resolution_key in sd_configs:",
                "        # Fallback to SD config if no SAR available",
                "        source_dar = source_width / source_height",
                "        target_aspect = '16:9' if source_dar > 4/3 else '4:3'",
                "        display_width = int(source_width * sd_configs[resolution_key][target_aspect] + 0.5)",
                "        if display_width % 2 != 0:",
                "            display_width += 1",
                "        print(f'Applying SD config correction: {source_width}x{source_height} -> {display_width}x{source_height} (DAR: {target_aspect})')",
                "        clip = core.resize.Spline36(clip, width=display_width, height=source_height, format=clip.format)",
                "        # Mark as fixed",
                "        if hasattr(clip, 'set_prop'):",
                "            clip = clip.set_prop('_AspectRatioFixed', 1)",
                "        source_width = display_width",
                "",
                "# Calculate final aspect ratio after any corrections",
                "source_aspect = source_width / source_height",
                f"target_aspect = {width}/{height}",
                "",
                f"# Check if we should stretch the video to fill target resolution",
                f"stretch_to_fill = {getattr(self, 'stretch_to_fill', False)}",
                f"no_black_bars = {getattr(self, 'no_black_bars', False)}",
                "",
                "if stretch_to_fill:",
                f"    # Directly resize to target dimensions, forcing aspect ratio change",
                f"    clip = core.resize.Spline36(clip, width={width}, height={height}, filter_param_a=2, format={current_rgb_format})",
                "else:",
                "    # Preserve aspect ratio with letterboxing/pillarboxing",
                "    # Determine new dimensions to fit within target resolution while preserving aspect ratio",
                "    if source_aspect > target_aspect:",
                f"        new_width = {width}",
                "        new_height = int(new_width / source_aspect + 0.5)",
                "    else:",
                f"        new_height = {height}",
                "        new_width = int(new_height * source_aspect + 0.5)",
                "",
                "    # Ensure dimensions are even",
                "    if new_height % 2 != 0: new_height += 1",
                "    if new_width % 2 != 0: new_width += 1",
                "",
                "    # Use Spline36 for better quality scaling",
                f"    clip = core.resize.Spline36(clip, width=new_width, height=new_height, filter_param_a=2, format={current_rgb_format})",
                "",
                f"    pad_left = max(0, ({width} - new_width) // 2)",
                f"    pad_right = max(0, {width} - new_width - pad_left)",
                f"    pad_top = max(0, ({height} - new_height) // 2)",
                f"    pad_bottom = max(0, {height} - new_height - pad_top)",
                "",
                "    # Only add black bars if the option is not disabled",
                "    if not no_black_bars and (pad_left > 0 or pad_top > 0):",
                "        clip = clip.std.AddBorders(",
                "            left=pad_left,",
                "            right=pad_right,",
                "            top=pad_top,",
                "            bottom=pad_bottom,",
                "            color=[0, 0, 0])",
                "",
                "# Final format conversion to YUV444P16",
                "clip = clip.resize.Bicubic(",
                "    format=vs.YUV444P16,",
                f"    matrix_s='{matrix_s}',",
                ")",
                ""
            ])
        
        if hasattr(self, 'hdr_mapping_settings') and self.hdr_mapping_settings and self.hdr_mapping_settings['enabled']:
            hdr_settings = self.hdr_mapping_settings
            lut_name = hdr_settings.get('lut')
            
            # LUT Download and Decryption Process
            lut_path = None
            try:
                # Retrieve and decrypt LUT from S3
                logger.info(f"[DEBUG] Downloading LUT '{lut_name}' for VapourSynth...")
                lut_path = self.retrieve_and_decrypt_lut(lut_name)
                logger.info(f"[DEBUG] LUT downloaded to {lut_path}")
            except Exception as e:
                logger.error(f"[ERROR] Failed to download LUT: {e}")
                lut_path = None
            
            # Extract parameters from HDR settings
            hdr_contrast = hdr_settings.get('contrast', 1000)  # Use 'contrast' from UI
            specular_value = hdr_settings.get('specular', 1.00)  # Get specular value from UI
            effect_value = hdr_settings.get('effect', 1.00)  # Get effect value from UI
            deeper_blacks_value = hdr_settings.get('deeper_blacks', 1.00)
            npl_value = min(10000, hdr_contrast)  # Use the contrast value directly as nits
         
            script_content.extend([
                "# Force SDR content to full range for HDR processing",
                "# Most SDR content is limited range, so we force the conversion for proper HDR",
                "# Get source color properties for reference",
                "props = clip.get_frame(0).props",
                "matrix_in = props.get('_MatrixCoefficients', 1)",  # Default to BT.709 if unknown
                "transfer_in = props.get('_TransferCharacteristics', 1)",  # Default to BT.709 if unknown
                "primaries_in = props.get('_ColorPrimaries', 1)",  # Default to BT.709 if unknown",
                "",
                "# Map numeric values to string names for VapourSynth",
                "matrix_map = {1: '709', 5: '470bg', 6: '170m', 7: '240m', 9: '2020ncl', 10: '2020cl', 11: 'chromancl', 12: 'chromacl', 13: 'ictcp'}",
                "transfer_map = {1: '709', 2: 'unspecified', 4: '470m', 5: '470bg', 6: '601', 7: '240m', 8: 'linear', 13: 'srgb', 14: '2020_10', 15: '2020_12', 16: 'st2084', 18: 'hlg'}",
                "primaries_map = {1: '709', 2: 'unspecified', 4: '470m', 5: '470bg', 6: '170m', 7: '240m', 8: 'film', 9: '2020', 10: 'st428', 11: 'xyz', 12: 'st431-2', 22: 'st432-1'}",
                "",
                "# Convert numeric values to string names with safety fallbacks",
                "matrix_in_s = matrix_map.get(matrix_in, '709')",
                "transfer_in_s = transfer_map.get(transfer_in, '709')",
                "primaries_in_s = primaries_map.get(primaries_in, '709')",
                "",
                "# Log detected properties",
                "print(f'Source matrix: {matrix_in_s}, transfer: {transfer_in_s}, primaries: {primaries_in_s}, range: full')",
                "",
            ])
           
            
            # Final HDR Output Format with proper nominal luminance
            # Stage 1: First convert SDR to linear light space
            # Replace the problematic expression with this fixed version
            script_content.extend([
                "# Final conversion to HDR output format with correct nominal luminance",
                "clip = core.resize.Bicubic(",
                "    clip=clip,",
                "    format=vs.YUV444P16,",  # Final output format
                "    matrix_in_s=matrix_in_s,",  # Use detected source matrix
                "    transfer_in_s=transfer_in_s,",  # Use detected source transfer
                "    primaries_in_s=primaries_in_s,",  # Use detected source primaries
                "    matrix_s='ictcp',",
                "    transfer_s='2020_12',",  # PQ curve for HDR10
                "    primaries_s='2020',",
                "    range_s='full',",   # Changed from 'full' to 'limited' for proper HDR output
                f"    nominal_luminance={npl_value},",  # Set proper HDR brightness using contrast value
                "    dither_type='error_diffusion'",
                ")",
                "",
            ])
            
            script_content.extend([
                "# Apply HDR Processing",
                "",
                "# Convert to RGB24 for LUT processing",
                "clip = core.resize.Bicubic(",
                "    clip=clip,",
                "    format=vs.RGBS,",
                f"    matrix_in_s='ictcp',",
                ")",
                ""
            ])
            
            script_content.extend([
                "# Apply HDR Processing",
                "",
                "# Convert to RGB24 for LUT processing",
                "clip = core.resize.Bicubic(",
                "    clip=clip,",
                "    format=vs.RGBS,",
                f"    matrix_in_s='2020ncl',",
                ")",
                ""
            ])
            
            if lut_path and os.path.exists(lut_path):
                try:
                    # Normalize path and escape special characters
                    lut_path_fixed = lut_path.replace('\\', '/')
                    
                    # Add TimeCube LUT application
                    script_content.extend([
                        "# Apply HDR LUT using TimeCube",
                        f"clip = core.timecube.Cube(clip, '{lut_path_fixed}')",
                        "",
                    ])
                    
                    # Enhanced cleanup with adaptive timing
                    def secure_lut_cleanup():
                        try:
                            # Determine appropriate delay based on active filters
                            base_delay = 3.0  # Increased base delay for all cases
                            additional_delay = 0.0
                            
                            # All filters categorized by processing intensity
                            heavy_filters = [
                                "Advanced Sharpen HQ", 
                                "Tekno3D Labs Ultra HQ Deband", 
                                "Tekno3D Labs Ultra HQ Deband Adaptive Grain1",
                                "Tekno3D Labs HQ Temporal Spatial Denoise", 
                                "MCDegrainSharp",
                                "Advanced Sharpen FAST",
                                "Compressed Video Enhancement",
                                "QTGMC Deinterlace"
                            ]
                            
                            medium_filters = [
                                "KNL Denoise",
                                "Tekno3D Labs Denoise MEDIUM",
                                "Tekno3D Labs Denoise HIGH",
                                "Deinterlace HQ",
                                "Fix Compression",
                                "Deblock"
                            ]
                            
                            light_filters = [
                                "Normal Deband",
                                "GradFun3 Deband + Grain",
                                "Film Grain",
                                "High Quality Grain",
                                "Advanced Film Grain",
                                "Overlay Branding"
                            ]
                            
                            if post_processing_settings:
                                # Check for heavy filters (add 2.0 seconds each)
                                for filter_name in heavy_filters:
                                    if filter_name in post_processing_settings and post_processing_settings[filter_name].get("enabled", False):
                                        additional_delay += 2.0
                                        logger.info(f"Adding extra delay (2.0s) for heavy filter: {filter_name}")
                                
                                # Check for medium filters (add 1.0 second each)
                                for filter_name in medium_filters:
                                    if filter_name in post_processing_settings and post_processing_settings[filter_name].get("enabled", False):
                                        additional_delay += 1.0
                                        logger.info(f"Adding extra delay (1.0s) for medium filter: {filter_name}")
                                
                                # Check for light filters (add 0.5 seconds each)
                                for filter_name in light_filters:
                                    if filter_name in post_processing_settings and post_processing_settings[filter_name].get("enabled", False):
                                        additional_delay += 0.5
                                        logger.info(f"Adding extra delay (0.5s) for light filter: {filter_name}")
                            
                            # Check for upscale models
                            if using_upscale:
                                additional_delay += 2.0
                                logger.info("Adding extra delay (2.0s) for upscale model")
                            
                            # Check for Waifu2x
                            if using_waifu2x:
                                additional_delay += 1.5
                                logger.info("Adding extra delay (1.5s) for Waifu2x")
                            
                            # Check for interpolation
                            if use_interpolation:
                                additional_delay += 2.0
                                logger.info("Adding extra delay (2.0s) for interpolation")
                                
                                # Additional delay for SVP (Motion AI)
                                if self.apply_smooth_motion != "Disabled":
                                    motion_ai_delay = 3.0
                                    if self.apply_smooth_motion in ["High", "Ultra", "Force Motion AI"]:
                                        motion_ai_delay = 4.0  # Even more delay for complex motion modes
                                    
                                    additional_delay += motion_ai_delay
                                    logger.info(f"Adding extra delay ({motion_ai_delay}s) for SVP ({self.apply_smooth_motion})")
                            
                            # Calculate total delay (increased maximum cap)
                            total_delay = min(base_delay + additional_delay, 25.0)
                            
                            logger.info(f"Waiting {total_delay:.2f} seconds before re-encrypting LUT file")
                            time.sleep(total_delay)
                            
                            # Try to verify VapourSynth has loaded the LUT
                            max_attempts = 3
                            for attempt in range(max_attempts):
                                try:
                                    # First check if file is still accessible (not already in use)
                                    with open(lut_path, 'rb') as test_file:
                                        # Just reading a byte to check access
                                        test_file.read(1)
                                    
                                    logger.info(f"Re-encrypting LUT file {lut_path}")
                                    
                                    # Read the content
                                    with open(lut_path, 'rb') as file:
                                        lut_content = file.read()
                                    
                                    # Encrypt it with a random key
                                    key = Fernet.generate_key()
                                    cipher_suite = Fernet(key)
                                    encrypted_data = cipher_suite.encrypt(lut_content)
                                    
                                    # Overwrite the file
                                    with open(lut_path, 'wb') as file:
                                        file.write(encrypted_data)
                                    
                                    # Hide the file
                                    self.set_file_attributes_hidden_vpy(lut_path)
                                    
                                    logger.info("LUT file successfully re-encrypted and hidden")
                                    break
                                
                                except (IOError, PermissionError) as access_error:
                                    # File likely still in use by VapourSynth
                                    if attempt < max_attempts - 1:
                                        retry_delay = 2.0
                                        logger.warning(f"LUT file still in use, waiting {retry_delay}s before retry ({attempt+1}/{max_attempts})")
                                        time.sleep(retry_delay)
                                    else:
                                        logger.error(f"Failed to access LUT file after {max_attempts} attempts: {access_error}")
                                
                                except Exception as e:
                                    logger.error(f"Error during LUT re-encryption (attempt {attempt+1}/{max_attempts}): {e}")
                                    if attempt < max_attempts - 1:
                                        time.sleep(2.0)
                                    else:
                                        break
                            
                        except Exception as e:
                            logger.error(f"Error in LUT cleanup process: {e}")
                    
                    # Start encryption in a separate thread
                    cleanup_thread = threading.Thread(target=secure_lut_cleanup)
                    cleanup_thread.daemon = True
                    cleanup_thread.start()
                
                except Exception as e:
                    logger.error(f"[ERROR] Failed to apply LUT in VapourSynth: {e}")
            
            
            
            
            # Final conversion to YUV with proper matrices
            script_content.extend([
                "# Final conversion to HDR YUV output format",
                "clip = core.resize.Bicubic(",
                "    clip=clip,",
                "    format=vs.YUV420P10,",  # Final output format
                "    matrix_s='2020ncl',",   # BT.2020 non-constant luminance
                "    transfer_s='st2084',",  # Maintain PQ curve
                "    primaries_s='2020',",   # Maintain BT.2020
                "    range_s='limited',",       # Output in full range
                "    dither_type='error_diffusion'",
                ")",
                "",
            ])

                            
            
            script_content.extend([
                "# Extract Y plane",
                "y = core.std.ShufflePlanes(clips=clip, planes=0, colorfamily=vs.GRAY)",
                "",
                "# 1. HDR Depth Enhancement (Specular)",
                f"if {specular_value} != 1.0:",
                f"    gamma_value = 1.0 - ({specular_value}-1.0)*0.2",
                f"    y = core.std.Levels(clip=y, gamma=gamma_value, min_in=0, max_in=1023, min_out=0, max_out=1023, planes=0)",
                "",
                "# 2. HDR Effect - Proportional contrast adjustment based on slider",
                f"if {effect_value} != 1.0:",
                f"    # Calculate effect intensity based on slider position",
                f"    if {effect_value} > 1.0:",
                f"        # For values > 1.0, increase contrast (gamma < 1.0)",
                f"        gamma_modifier = 1.0 - (({effect_value} - 1.0) * 0.3)",  # Range from 1.0 down to 0.7 as slider goes up",
                f"        black_lift = int(({effect_value} - 1.0) * 100)",  # Black level 0-100 as slider increases",
                f"        y = core.std.Levels(clip=y, min_in=black_lift, max_in=1023, min_out=0, max_out=1023, gamma=gamma_modifier, planes=0)",
                f"    else:",
                f"        # For values < 1.0, decrease contrast (gamma > 1.0)",
                f"        gamma_modifier = 1.0 + ((1.0 - {effect_value}) * 0.3)",  # Range from 1.0 up to 1.15 as slider goes down",
                f"        y = core.std.Levels(clip=y, min_in=0, max_in=1023, min_out=0, max_out=1023, gamma=gamma_modifier, planes=0)",
                "",
                "# 3. HDR Deeper Blacks - DIRECT black level adjustment with no masking for guaranteed effect",
                f"if {deeper_blacks_value} != 1.0:",
                f"    # For deeper blacks - directly raise black floor by up to 200 levels!",
                f"    if {deeper_blacks_value} > 1.0:",
                f"        # Very aggressive black level adjustment that will DEFINITELY be visible",
                f"        black_level = int(200 * ({deeper_blacks_value} - 1.0))",
                f"        y = core.std.Levels(clip=y, min_in=black_level, max_in=1023, min_out=0, max_out=1023, planes=0)",
                f"    else:",
                f"        # For lighter blacks - lift shadows by up to 100 levels",
                f"        black_level = int(100 * (1.0 - {deeper_blacks_value}))",
                f"        y = core.std.Levels(clip=y, min_in=0, max_in=1023, min_out=black_level, max_out=1023, planes=0)",
                "",
                "# Merge modified Y with original UV planes",
                "clip = core.std.ShufflePlanes(clips=[y, clip, clip], planes=[0, 1, 2], colorfamily=vs.YUV)",
                "",
            ])
            
            # Set HDR metadata based on contrast
            # Set HDR metadata based on contrast
            if hasattr(self, 'hdr_mastering_enabled') and self.hdr_mastering_enabled:
                hdr_contrast = hdr_settings['contrast']
                max_cll = min(10000, hdr_contrast + 100)  # Max content light level
                max_fall = min(1000, hdr_contrast // 2)   # Max frame-average light level
                script_content.extend([
                    f"# Set HDR metadata",
                    f"clip = core.std.SetFrameProp(clip, prop='_MasteringDisplayPrimaries', data=[13250, 34500, 7500, 3000, 34000, 16000])",  # RGB primaries
                    f"clip = core.std.SetFrameProp(clip, prop='_MasteringDisplayWhitePoint', data=[15635, 16450])",  # White point
                    f"clip = core.std.SetFrameProp(clip, prop='_MasteringDisplayMaxLuminance', intval={npl_value*10000})",  # Convert to 0.0001 nits
                    f"clip = core.std.SetFrameProp(clip, prop='_MasteringDisplayMinLuminance', intval=50)",  # Min luminance
                    f"clip = core.std.SetFrameProp(clip, prop='_MaxCLL', intval={max_cll})",
                    f"clip = core.std.SetFrameProp(clip, prop='_MaxFALL', intval={max_fall})",
                    f"clip = core.std.SetFrameProp(clip, prop='_ColorRange', intval={1 if self.is_full_range else 0})",  # 0=limited, 1=full
                    f"clip = core.std.SetFrameProp(clip, prop='_ColorPrimaries', intval=9)",  # 9 = BT.2020
                    f"clip = core.std.SetFrameProp(clip, prop='_TransferCharacteristics', intval=16)",  # 16 = SMPTE ST 2084 (PQ)
                    f"clip = core.std.SetFrameProp(clip, prop='_MatrixCoefficients', intval=9)",  # 9 = BT.2020nc
                ])
            
            self.is_hdr = True
                    
        else:
        
            
            
            matrix_s = self.get_vapoursynth_matrix(self.colorspace)
            script_content.extend([
                "# Final format conversion to YUV420P10",
                "clip = clip.resize.Bicubic(",
                "    format=vs.YUV444P16,",
                #f"    matrix_in_s='{matrix_s}',",
                f"    matrix_s='{matrix_s}',",
                #"    filter_param_a=2",
                ")",
                #"# Apply mild sharpening for text clarity",
                #"clip = core.std.Expr(clips=[clip, clip.std.Convolution(matrix=[0, -1, 0, -1, 5, -1, 0, -1, 0])], expr=['x 0.9 * y 0.1 * +'])",
            ])
            
        if self.is_hdr:  # Add this condition to handle HDR-specific black screen creation
            if self.black_screen_enabled:
                script_content.extend([
                    "# Add 15 second black screen with direct YUV HDR creation",
                    "fps_num = clip.fps_num",
                    "fps_den = clip.fps_den",
                    "black_frames = int(15 * fps_num / fps_den)",
                    
                    # Create YUV black directly in the exact same format as the main clip
                    "black = core.std.BlankClip(clip, length=black_frames)",
                    
                    # Match framerate 
                    "black = core.std.AssumeFPS(black, fpsnum=fps_num, fpsden=fps_den)",
                    
                    # Simple concatenation - should work since formats are identical
                    "clip = clip + black",
                ])
        else:
            # Original non-HDR black screen code remains unchanged
            if self.black_screen_enabled:
                script_content.extend([
                    "# Add 15 second black screen",
                    "fps_num = clip.fps_num",
                    "fps_den = clip.fps_den",
                    "black_frames = int(15 * fps_num / fps_den)",
                    
                    "# Create a pure RGB black clip first",
                    f"black_rgb = core.std.BlankClip(width=clip.width, height=clip.height, format={current_rgb_format}, length=black_frames, color=[0, 0, 0])",
                    
                    "# Convert to YUV422P10 using the same matrix as the main clip",
                    f"matrix_s = '{self.get_vapoursynth_matrix(self.colorspace)}'",
                    "black = core.resize.Bicubic(black_rgb, format=vs.YUV444P16, matrix_s=matrix_s)",
                    
                    "# Match framerate",
                    "black = core.std.AssumeFPS(black, fpsnum=fps_num, fpsden=fps_den)",
                    
                    "# For debugging, output info about the clips",
                    "print(f'Main clip format: {clip.format.name}, color family: {clip.format.color_family}, bits: {clip.format.bits_per_sample}')",
                    "print(f'Black clip format: {black.format.name}, color family: {black.format.color_family}, bits: {black.format.bits_per_sample}')",
                    
                    "# Combine clips - this should now work properly",
                    "clip = clip + black",
                ])
                    

        
        if hasattr(self, 'overlay_enabled') and self.overlay_enabled and self.overlay_image_path:
            safe_path = str(self.overlay_image_path).replace('\\', '/')
            if os.path.exists(safe_path):
                opacity = getattr(self, 'overlay_opacity', 100) / 100.0  # Use 100 as default if not set
                position = getattr(self, 'overlay_position', 'Center')  # Default position is Center
                scale_factor = getattr(self, 'overlay_scale_factor', 'Fit to Video')  # Default scale
                duration = getattr(self, 'overlay_duration', 10)  # Default 10 seconds
                fadeout = getattr(self, 'overlay_fadeout', 2)  # Default 2 seconds fadeout
                start_delay = getattr(self, 'overlay_start_delay', 0)  # Default 0 seconds delay
                
                script_content.extend([
                    "# Load overlay",
                    f"overlay_path = r'{safe_path}'",
                    "print(f'Loading overlay from: {overlay_path}')",
                    "",
                    "# Get file extension",
                    "import os",
                    "file_ext = os.path.splitext(overlay_path)[1].lower()",
                    "",
                    "# Load PNG files with ImwriSource to preserve alpha channel",
                    "if file_ext == '.png':",
                    "    try:",
                    "        # ImwriSource preserves alpha channel in PNGs",
                    "        overlay = core.imwri.Read(overlay_path)",
                    "        print('Loaded PNG with ImwriSource to preserve alpha')",
                    "        # Check if alpha channel exists by checking format",
                    "        has_alpha = overlay.format.name.endswith('A')",
                    "        print(f'Format: {overlay.format.name}, Has alpha: {has_alpha}')",
                    "    except Exception as e:",
                    "        print(f'ImwriSource failed: {e}, trying standard loaders')",
                    "        has_alpha = False",
                    "        # Fallback to standard loaders",
                    "        try:",
                    "            overlay = core.ffms2.Source(source=overlay_path, cache=False)",
                    "            print(f'Loaded overlay with FFMS2: {overlay.format.name}')",
                    "        except Exception as e:",
                    "            print(f'FFMS2 failed: {e}, trying LSMASH')",
                    "            overlay = core.lsmas.LWLibavSource(source=overlay_path)",
                    "            print(f'Loaded overlay with LSMASH: {overlay.format.name}')",
                    "else:",
                    "    # For non-PNG files use standard loaders",
                    "    has_alpha = False",
                    "    try:",
                    "        overlay = core.ffms2.Source(source=overlay_path, cache=False)",
                    "        print(f'Loaded overlay with FFMS2: {overlay.format.name}')",
                    "    except Exception as e:",
                    "        print(f'FFMS2 failed: {e}, trying LSMASH')",
                    "        overlay = core.lsmas.LWLibavSource(source=overlay_path)",
                    "        print(f'Loaded overlay with LSMASH: {overlay.format.name}')",
                    "",
                    "# Get video information for timing calculations",
                    "# Calculate FPS from clip properties",
                    "fps_num = clip.fps.numerator",
                    "fps_den = clip.fps.denominator",
                    "fps = fps_num / fps_den if fps_den != 0 else 30",
                    "total_frames = clip.num_frames",
                    "video_duration = total_frames / fps",
                    "",
                    f"# Overlay timing parameters (in seconds)",
                    f"overlay_start = {start_delay}",
                    f"overlay_duration = {duration}",
                    f"overlay_fadeout = {fadeout}",
                    "",
                    "# Convert timing to frames",
                    "start_frame = int(overlay_start * fps)",
                    "duration_frames = int(overlay_duration * fps)",
                    "fadeout_frames = int(overlay_fadeout * fps)",
                    "",
                    "# Calculate end frame with fadeout",
                    "end_frame = start_frame + duration_frames",
                    "fadeout_start = end_frame - fadeout_frames",
                    "",
                    "# Make sure we don't exceed video length",
                    "if end_frame >= total_frames:",
                    "    end_frame = total_frames - 1",
                    "    fadeout_start = end_frame - fadeout_frames",
                    "",
                    "# Make sure fadeout_start doesn't go before start_frame",
                    "if fadeout_start < start_frame:",
                    "    fadeout_start = start_frame",
                    "",
                    "print(f'Overlay timing: start={start_frame}, end={end_frame}, fadeout_start={fadeout_start}')",
                    "",
                    "# Store original dimensions for scaling calculations",
                    "orig_width, orig_height = overlay.width, overlay.height",
                    "target_width, target_height = clip.width, clip.height",
                    f"scale_option = '{scale_factor}'  # Scale option from UI",
                    f"position_option = '{position}'  # Position option from UI",
                    "",
                    "# Calculate dimensions based on scale option",
                    "scaled_width, scaled_height = target_width, target_height  # Default dimensions",
                    "aspect_ratio = orig_width / orig_height",
                    "",
                    "if scale_option == 'Fit to Video':",
                    "    # Calculate to maintain aspect ratio while fitting",
                    "    if orig_width / target_width > orig_height / target_height:",
                    "        # Width is the limiting factor",
                    "        scaled_width = target_width",
                    "        scaled_height = int(scaled_width / aspect_ratio)",
                    "    else:",
                    "        # Height is the limiting factor",
                    "        scaled_height = target_height",
                    "        scaled_width = int(scaled_height * aspect_ratio)",
                    "elif scale_option == 'Fill Screen':",
                    "    # Scale to fill entire video frame, may crop edges",
                    "    if orig_width / target_width < orig_height / target_height:",
                    "        # Width is the limiting factor",
                    "        scaled_width = target_width",
                    "        scaled_height = int(scaled_width / aspect_ratio)",
                    "    else:",
                    "        # Height is the limiting factor",
                    "        scaled_height = target_height",
                    "        scaled_width = int(scaled_height * aspect_ratio)",
                    "elif scale_option == '25%':",
                    "    # Scale to 25% of original size",
                    "    scaled_width = int(orig_width * 0.25)",
                    "    scaled_height = int(orig_height * 0.25)",
                    "elif scale_option == '50%':",
                    "    # Scale to 50% of original size",
                    "    scaled_width = int(orig_width * 0.5)",
                    "    scaled_height = int(orig_height * 0.5)",
                    "elif scale_option == 'Original Size':",
                    "    # Keep original dimensions",
                    "    scaled_width, scaled_height = orig_width, orig_height",
                    "elif scale_option == '150%':",
                    "    # Scale to 150% of original size",
                    "    scaled_width = int(orig_width * 1.5)",
                    "    scaled_height = int(orig_height * 1.5)",
                    "elif scale_option == '200%':",
                    "    # Scale to 200% of original size",
                    "    scaled_width = int(orig_width * 2)",
                    "    scaled_height = int(orig_height * 2)",
                    "",
                    "# Ensure scaled dimensions are even (required for some color formats, especially HDR)",
                    "if scaled_width % 2 != 0:",
                    "    scaled_width += 1",
                    "if scaled_height % 2 != 0:",
                    "    scaled_height += 1",
                    "",
                    "# Calculate position coordinates based on position option",
                    "left, top = 0, 0",
                    "",
                    "if position_option == 'Center':",
                    "    left = (target_width - scaled_width) // 2",
                    "    top = (target_height - scaled_height) // 2",
                    "elif position_option == 'Top Left':",
                    "    left, top = 0, 0",
                    "elif position_option == 'Top Center':",
                    "    left = (target_width - scaled_width) // 2",
                    "    top = 0",
                    "elif position_option == 'Top Right':",
                    "    left = target_width - scaled_width",
                    "    top = 0",
                    "elif position_option == 'Bottom Left':",
                    "    left = 0",
                    "    top = target_height - scaled_height",
                    "elif position_option == 'Bottom Center':",
                    "    left = (target_width - scaled_width) // 2",
                    "    top = target_height - scaled_height",
                    "elif position_option == 'Bottom Right':",
                    "    left = target_width - scaled_width",
                    "    top = target_height - scaled_height",
                    "",
                    "# Ensure left and top are non-negative",
                    "left = max(0, left)",
                    "top = max(0, top)",
                    "",
                    "# Ensure left and top are even (required for AddBorders in certain formats)",
                    "if left % 2 != 0:",
                    "    left += 1",
                    "if top % 2 != 0:",
                    "    top += 1",
                    "",
                    "# Calculate right and bottom borders, ensuring they're even",
                    "right = target_width - scaled_width - left",
                    "bottom = target_height - scaled_height - top",
                    "",
                    "# Ensure right and bottom are non-negative and even",
                    "right = max(0, right)",
                    "bottom = max(0, bottom)",
                    "if right % 2 != 0:",
                    "    right += 1",
                    "    # If this caused the total width to exceed target, adjust left",
                    "    if left > 0 and (scaled_width + left + right > target_width):",
                    "        left -= 2  # Reduce by 2 to maintain evenness",
                    "if bottom % 2 != 0:",
                    "    bottom += 1",
                    "    # If this caused the total height to exceed target, adjust top",
                    "    if top > 0 and (scaled_height + top + bottom > target_height):",
                    "        top -= 2  # Reduce by 2 to maintain evenness",
                    "",
                    "# For alpha PNG using ImwriSource, handle alpha channel properly",
                    "if has_alpha:",
                    "    # First scale the overlay while preserving alpha",
                    "    overlay = core.resize.Bicubic(",
                    "        overlay,",
                    "        width=scaled_width,",
                    "        height=scaled_height,",
                    "    )",
                    "    ",
                    "    # Position the overlay with alpha by adding borders with even dimensions",
                    "    overlay = core.std.AddBorders(",
                    "        clip=overlay,",
                    "        left=left,",
                    "        right=right,",
                    "        top=top,",
                    "        bottom=bottom",
                    "    )",
                    "    ",
                    "    # Make overlay length match the clip length for proper trimming",
                    "    if overlay.num_frames == 1:",
                    "        overlay = core.std.Loop(overlay, total_frames)",
                    "    elif overlay.num_frames < total_frames:",
                    "        overlay = core.std.Loop(overlay, total_frames // overlay.num_frames + 1)",
                    "        overlay = core.std.Trim(overlay, 0, total_frames-1)",
                    "    ",
                    "    # Convert background clip to RGB24 to match overlay",
                    "    rgb_clip = core.resize.Bicubic(",
                    "        clip,",
                    "        format=vs.RGB24,",
                    f"        matrix_s='{matrix_s}'",
                    "    )",
                    "    ",
                    "    # For RGBA format, the alpha plane is usually the 4th plane (index 3)",
                    "    # Check format to determine alpha plane index",
                    "    if overlay.format.name in ['RGBA', 'RGBAP']:",
                    "        alpha_plane = 3  # Alpha is the 4th plane (index 3) in RGBA",
                    "    else:",
                    "        alpha_plane = overlay.format.num_planes - 1  # Assume last plane is alpha",
                    "    ",
                    "    # Extract alpha channel safely",
                    "    alpha = core.std.ShufflePlanes(overlay, alpha_plane, vs.GRAY)",
                    "    ",
                    "    # Apply opacity to alpha channel",
                    f"    alpha = core.std.Expr([alpha], 'x {opacity} *')",
                    "    ",
                    "    # Apply overlay with alpha to RGB clip for the full duration",
                    "    merged_full = core.std.MaskedMerge(rgb_clip, overlay, alpha, planes=[0, 1, 2])",
                    "    ",
                    "    # Handle fadeout if needed",
                    "    if overlay_fadeout > 0 and fadeout_frames > 0 and fadeout_start < end_frame:",
                    "        # Create fadeout frames individually",
                    "        fadeout_clips = []",
                    "        ",
                    "        # Add the part before fadeout begins",
                    "        if start_frame < fadeout_start:",
                    "            before_fade = core.std.Trim(merged_full, start_frame, fadeout_start-1)",
                    "            fadeout_clips.append(before_fade)",
                    "        ",
                    "        # Create each fadeout frame with decreasing opacity",
                    "        for i in range(fadeout_frames):",
                    "            frame_pos = fadeout_start + i",
                    "            if frame_pos >= total_frames:",
                    "                break",
                    "                ",
                    "            # Calculate decreasing opacity",
                    "            fade_opacity = 1.0 - (i / fadeout_frames)",
                    "            ",
                    "            # Apply faded opacity to alpha channel",
                    "            faded_alpha = core.std.Expr([alpha], f'x {fade_opacity} *')",
                    "            ",
                    "            # Create frame with faded opacity",
                    "            frame_rgb = core.std.Trim(rgb_clip, frame_pos, frame_pos)",
                    "            frame_overlay = core.std.Trim(overlay, frame_pos, frame_pos)",
                    "            frame_alpha = core.std.Trim(faded_alpha, frame_pos, frame_pos)",
                    "            frame_merged = core.std.MaskedMerge(frame_rgb, frame_overlay, frame_alpha, planes=[0, 1, 2])",
                    "            ",
                    "            fadeout_clips.append(frame_merged)",
                    "        ",
                    "        # Add the clips together",
                    "        overlay_clip = core.std.Splice(fadeout_clips, mismatch=True)",
                    "    else:",
                    "        # Just trim to the desired duration if no fadeout",
                    "        overlay_clip = core.std.Trim(merged_full, start_frame, end_frame)",
                    "    ",
                    "    # Add the part before the overlay starts",
                    "    if start_frame > 0:",
                    "        before_clip = core.std.Trim(rgb_clip, 0, start_frame-1)",
                    "        overlay_clip = core.std.Splice([before_clip, overlay_clip], mismatch=True)",
                    "    ",
                    "    # Add the part after the overlay ends",
                    "    if end_frame < total_frames - 1:",
                    "        after_clip = core.std.Trim(rgb_clip, end_frame+1, total_frames-1)",
                    "        overlay_clip = core.std.Splice([overlay_clip, after_clip], mismatch=True)",
                    "    ",
                    "    # Convert back to original format",
                    "    clip = core.resize.Bicubic(",
                    "        overlay_clip,",
                    "        format=clip.format,",
                    f"        matrix_s='{matrix_s}'",
                    "    )",
                    "else:",
                    "    # Standard processing for non-alpha content",
                    "    # Scale the overlay",
                    "    overlay = core.resize.Bicubic(",
                    "        overlay,",
                    "        width=scaled_width,",
                    "        height=scaled_height,",
                    "        format=clip.format,",
                    f"        matrix_s='{matrix_s}'",
                    "    )",
                    "    ",
                    "    # Save unpositioned overlay for mask extraction",
                    "    orig_overlay = overlay",
                    "    ",
                    "    # Position the overlay by adding borders with even dimensions",
                    "    overlay = core.std.AddBorders(",
                    "        clip=overlay,",
                    "        left=left,",
                    "        right=right,",
                    "        top=top,",
                    "        bottom=bottom",
                    "    )",
                    "    ",
                    "    # Make overlay length match the clip length for proper trimming",
                    "    if overlay.num_frames == 1:",
                    "        overlay = core.std.Loop(overlay, total_frames)",
                    "    elif overlay.num_frames < total_frames:",
                    "        overlay = core.std.Loop(overlay, total_frames // overlay.num_frames + 1)",
                    "        overlay = core.std.Trim(overlay, 0, total_frames-1)",
                    "    ",
                    "    # Create mask based on image type",
                    "    if file_ext in ['.jpg', '.jpeg', '.png'] and 'rating' in overlay_path.lower():",
                    "        # For rating screens with green backgrounds",
                    "        if orig_overlay.format.color_family == vs.YUV:",
                    "            y = core.std.ShufflePlanes(orig_overlay, 0, vs.GRAY)",
                    "            orig_mask = core.std.Expr([y], 'x 180 > x 0 ?')",
                    "        else:",
                    "            r = core.std.ShufflePlanes(orig_overlay, 0, vs.GRAY)",
                    "            orig_mask = core.std.Expr([r], 'x 180 > x 0 ?')",
                    "    elif file_ext == '.png' and not has_alpha:",
                    "        # Special handling for PNG without alpha (white text)",
                    "        if orig_overlay.format.color_family == vs.YUV:",
                    "            y = core.std.ShufflePlanes(orig_overlay, 0, vs.GRAY)",
                    "            orig_mask = core.std.Expr([y], 'x 230 > x 0 ?')",
                    "        else:",
                    "            r = core.std.ShufflePlanes(orig_overlay, 0, vs.GRAY)",
                    "            g = core.std.ShufflePlanes(orig_overlay, 1, vs.GRAY)",
                    "            b = core.std.ShufflePlanes(orig_overlay, 2, vs.GRAY)",
                    "            orig_mask = core.std.Expr([r, g, b], 'x 230 > y 230 > and z 230 > and x 0 ?')",
                    "    else:",
                    "        # FIXED LUMAKEY for black backgrounds (using proper black thresholds)",
                    "        if orig_overlay.format.color_family == vs.YUV:",
                    "            # In YUV, create a strict lumakey mask that completely zeroes out black areas",
                    "            # Y value for black is around 16 in 8-bit YUV",
                    "            y = core.std.ShufflePlanes(orig_overlay, 0, vs.GRAY)",
                    "            # The key fix: convert any pixel near black to zero, otherwise keep Y value unchanged",
                    "            bits = y.format.bits_per_sample",
                    "            black_threshold = 16 << (bits - 8) if bits > 8 else 16",
                    "            black_tolerance = 8 << (bits - 8) if bits > 8 else 8",
                    "            orig_mask = core.std.Expr([y], f'x {black_threshold + black_tolerance} < 0 x ?')",
                    "        else:",
                    "            # In RGB formats, use green channel for mask but ensure black areas are transparent",
                    "            r = core.std.ShufflePlanes(orig_overlay, 0, vs.GRAY)",
                    "            g = core.std.ShufflePlanes(orig_overlay, 1, vs.GRAY)",
                    "            b = core.std.ShufflePlanes(orig_overlay, 2, vs.GRAY)",
                    "            # Create a better mask: pixels where R+G+B is below threshold (near black) become transparent",
                    "            orig_mask = core.std.Expr([r, g, b], 'x y + z + 30 < 0 g ?')",
                    "    ",
                    "    # Position the mask with even borders",
                    "    positioned_mask = core.std.AddBorders(",
                    "        clip=orig_mask,",
                    "        left=left,",
                    "        right=right,",
                    "        top=top,",
                    "        bottom=bottom",
                    "    )",
                    "    ",
                    "    # Get correct mask format based on bit depth",
                    "    bits = clip.format.bits_per_sample",
                    "    if bits == 8:",
                    "        mask_format = vs.GRAY8",
                    "    elif bits == 10:",
                    "        mask_format = vs.GRAY10",
                    "    elif bits == 12:",
                    "        mask_format = vs.GRAY12",
                    "    elif bits == 14:",
                    "        mask_format = vs.GRAY14",
                    "    elif bits == 16:",
                    "        mask_format = vs.GRAY16",
                    "    else:",
                    "        mask_format = vs.GRAY8",
                    "    ",
                    "    # Prepare the mask with proper format and opacity",
                    "    mask = core.resize.Bicubic(positioned_mask, format=mask_format)",
                    f"    mask = core.std.Expr([mask], 'x {opacity} *')",
                    "    ",
                    "    # Make mask the same length as the clip (for static images)",
                    "    if mask.num_frames == 1:",
                    "        mask = core.std.Loop(mask, total_frames)",
                    "    elif mask.num_frames < total_frames:",
                    "        mask = core.std.Loop(mask, total_frames // mask.num_frames + 1)",
                    "        mask = core.std.Trim(mask, 0, total_frames-1)",
                    "    ",
                    "    # Apply overlay for the full duration",
                    "    merged_full = core.std.MaskedMerge(clip, overlay, mask, planes=[0, 1, 2])",
                    "    ",
                    "    # Handle fadeout if needed",
                    "    if overlay_fadeout > 0 and fadeout_frames > 0 and fadeout_start < end_frame:",
                    "        # Create fadeout frames individually",
                    "        fadeout_clips = []",
                    "        ",
                    "        # Add the part before fadeout begins",
                    "        if start_frame < fadeout_start:",
                    "            before_fade = core.std.Trim(merged_full, start_frame, fadeout_start-1)",
                    "            fadeout_clips.append(before_fade)",
                    "        ",
                    "        # Create each fadeout frame with decreasing opacity",
                    "        for i in range(fadeout_frames):",
                    "            frame_pos = fadeout_start + i",
                    "            if frame_pos >= total_frames:",
                    "                break",
                    "                ",
                    "            # Calculate decreasing opacity",
                    "            fade_opacity = 1.0 - (i / fadeout_frames)",
                    "            ",
                    "            # Apply faded opacity to mask",
                    "            faded_mask = core.std.Expr([mask], f'x {fade_opacity} *')",
                    "            ",
                    "            # Create frame with faded opacity",
                    "            frame_clip = core.std.Trim(clip, frame_pos, frame_pos)",
                    "            frame_overlay = core.std.Trim(overlay, frame_pos, frame_pos)",
                    "            frame_mask = core.std.Trim(faded_mask, frame_pos, frame_pos)",
                    "            frame_merged = core.std.MaskedMerge(frame_clip, frame_overlay, frame_mask, planes=[0, 1, 2])",
                    "            ",
                    "            fadeout_clips.append(frame_merged)",
                    "        ",
                    "        # Add the clips together",
                    "        overlay_clip = core.std.Splice(fadeout_clips, mismatch=True)",
                    "    else:",
                    "        # Just trim to the desired duration if no fadeout",
                    "        overlay_clip = core.std.Trim(merged_full, start_frame, end_frame)",
                    "    ",
                    "    # Keep original clip for parts where overlay isn't shown",
                    "    # Add the part before the overlay starts",
                    "    if start_frame > 0:",
                    "        before_clip = core.std.Trim(clip, 0, start_frame-1)",
                    "        overlay_clip = core.std.Splice([before_clip, overlay_clip], mismatch=True)",
                    "    ",
                    "    # Add the part after the overlay ends",
                    "    if end_frame < total_frames - 1:",
                    "        after_clip = core.std.Trim(clip, end_frame+1, total_frames-1)",
                    "        overlay_clip = core.std.Splice([overlay_clip, after_clip], mismatch=True)",
                    "    ",
                    "    # Set the final clip",
                    "    clip = overlay_clip",
                    "    ",
                    "print('Overlay applied successfully with duration control and fadeout')",
                ])

                    
        # Then the final output lines
        script_content.extend([
            "clip.set_output()",
            "print('[INFO] Processing pipeline initialized successfully')"
        ])



        #self.revert_file_attributes(vpy_script_path)

        # Replace the current if-else block with this:

        with open(vpy_script_path, 'w') as script_file:
            script_file.write('\n'.join(script_content))
        logger.info(f"Script successfully written to {vpy_script_path}")

        # Check if HDR mastering is enabled
        is_hdr_mastering = hasattr(self, 'hdr_mastering_enabled') and self.hdr_mastering_enabled

        if use_interpolation or using_waifu2x or using_upscale or is_hdr_mastering:
            self.fake_progress_value = 0
            self.optimization_in_progress = True
            
            # Base messages
            base_messages = [
                "Initializing TensorRT engine...",
                "Optimizing models...",
                "Preparing processing pipeline..."
            ]
            
            # HDR specific messages if HDR mastering is enabled
            if is_hdr_mastering:
                hdr_contrast = self.hdr_mapping_settings.get('contrast', 1000) if hasattr(self, 'hdr_mapping_settings') else 1000
                hdr_base_message = f"HDR Mastering ({hdr_contrast} nits) in progress..."
                
                # Check if other features are also enabled
                if using_upscale or using_waifu2x or use_interpolation:
                    hdr_messages = [
                        hdr_base_message,
                        "Setting up HDR color space conversion...",
                        "Configuring HDR metadata..."
                    ]
                    
                    # Determine which other features are enabled for combined status
                    if using_upscale:
                        hdr_messages.append("Preparing HDR Upscaling pipeline...")
                    if using_waifu2x:
                        hdr_messages.append("Preparing HDR AI Enhancement pipeline...")
                    if use_interpolation:
                        hdr_messages.append("Preparing HDR Interpolation pipeline...")
                        
                    self.status_messages = hdr_messages
                else:
                    # Only HDR mastering is enabled
                    self.status_messages = [
                        hdr_base_message,
                        "Setting up HDR color space conversion...",
                        "Configuring HDR metadata...",
                        "Preparing PQ curve and color primaries...",
                        "Finalizing HDR output pipeline..."
                    ]
            # If HDR mastering is not enabled, use the original logic for other features
            elif using_upscale and not using_waifu2x and not use_interpolation:  # ONLY upscale
                self.status_messages = [
                    "Optimizing engine for AI Model Upscaling, please wait...",
                    *base_messages
                ]
            elif using_waifu2x and not using_upscale and not use_interpolation:  # ONLY SCUNet
                self.status_messages = [
                    "Optimizing, please wait...",
                    *base_messages
                ]
            elif use_interpolation and not using_waifu2x and not using_upscale:  # ONLY interpolation
                self.status_messages = [
                    "Optimizing engine for Interpolation, please wait...",
                    *base_messages
                ]
            elif use_interpolation and using_upscale and not using_waifu2x:  # Interpolation + Upscale
                self.status_messages = [
                    "Optimizing engine for Interpolation and AI Model Upscaling, please wait...",
                    *base_messages
                ]
            elif use_interpolation and using_waifu2x and not using_upscale:  # Interpolation + SCUNet
                self.status_messages = [
                    "Optimizing engine for Interpolation, please wait...",
                    *base_messages
                ]
            elif using_waifu2x and using_upscale and not use_interpolation:  # SCUNet + Upscale
                self.status_messages = [
                    "Optimizing engine for AI Model Upscaling please wait...",
                    *base_messages
                ]
            else:  # All three or any other combination
                self.status_messages = [
                    "Optimizing engine for all selected processing modes, please wait...",
                    *base_messages
                ]
            
            self.message_index = 0
            self.status_updated.emit(self.status_messages[0])
            self.start_fake_optimization_progress()
        else:
            self.optimization_in_progress = False

        return vpy_script_path
        
      

    except Exception as e:
        self.optimization_in_progress = False
        self.progress_updated.emit(0)
        error_message = f"Script error: {e}\n{traceback.format_exc()}"
        self.error.emit(error_message)
        print(error_message)
        raise
    finally:
        # Clean up CUDA context
        cuda_context.pop()