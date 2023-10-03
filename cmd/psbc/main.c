#include <errno.h>
#include <stdio.h>
#include <string.h>

#include <gnm/pssl/types.h>

#include "aco_interface.h"
#include "amdgfxregs.h"
#include "nir/radv_nir.h"
#include "radv_aco_shader_info.h"
#include "radv_private.h"

#include "crc32_sb.h"

static const char* VERSION_STR = "0.0.1";

typedef struct {
	const char* inputfile;
	const char* outputfile;
	const char* entrypoint;
	gl_shader_stage stage;
	bool showhelp;
	bool neo;
	bool optimise;
	bool verbose;
} CmdOptions;

static inline gl_shader_stage findstage(const char* name) {
	if (!strcmp(name, "vertex")) {
		return MESA_SHADER_VERTEX;
	} else if (!strcmp(name, "tess-ctrl")) {
		return MESA_SHADER_TESS_CTRL;
	} else if (!strcmp(name, "tess-eval")) {
		return MESA_SHADER_TESS_EVAL;
	} else if (!strcmp(name, "geometry")) {
		return MESA_SHADER_GEOMETRY;
	} else if (!strcmp(name, "fragment")) {
		return MESA_SHADER_FRAGMENT;
	} else if (!strcmp(name, "compute")) {
		return MESA_SHADER_COMPUTE;
	} else if (!strcmp(name, "task")) {
		return MESA_SHADER_TASK;
	}
	return MESA_SHADER_NONE;
}

static CmdOptions parsecmdoptions(int argc, char* argv[]) {
	CmdOptions res = {
	    .entrypoint = "main",
	    .stage = MESA_SHADER_NONE,
	    .optimise = true,
	};

	for (int i = 0; i < argc; i += 1) {
		const char* curarg = argv[i];
		if (!strcmp(curarg, "-h")) {
			res.showhelp = true;
		} else if (!strcmp(curarg, "-f")) {
			if (i + 1 < argc) {
				res.inputfile = argv[i + 1];
			}
		} else if (!strcmp(curarg, "-o")) {
			if (i + 1 < argc) {
				res.outputfile = argv[i + 1];
			}
		} else if (!strcmp(curarg, "-e")) {
			if (i + 1 < argc) {
				res.entrypoint = argv[i + 1];
			}
		} else if (!strcmp(curarg, "-s")) {
			if (i + 1 < argc) {
				res.stage = findstage(argv[i + 1]);
			}
		} else if (!strcmp(curarg, "-n")) {
			res.neo = true;
		} else if (!strcmp(curarg, "-Od")) {
			res.optimise = false;
		} else if (!strcmp(curarg, "-vv")) {
			res.verbose = true;
		}
	}

	return res;
}

static inline void showhelp(void) {
	printf(
	    "psbc %s\n"
	    "Usage:\n"
	    "\t-f [path] -- The input SPIRV file to compile\n"
	    "\t-o [path] -- The output compile GCN shader file\n"
	    "\t-e [entrypoint] -- The entrypoint's name (default: \"main\")\n"
	    "\t-s [stage] -- The shader's stage name\n"
	    "\t-Od -- Disable some optimisations\n"
	    "\t-n -- Target PS4 Pro (NEO) instead of base PS4\n"
	    "\t-vv -- Enable verbose messages output\n"
	    "\t-h -- Show this help message\n",
	    VERSION_STR
	);
}

static inline _Noreturn void fatal(const char* msg) {
	fprintf(stderr, "%s\n", msg);
	exit(EXIT_FAILURE);
}
static inline _Noreturn void fatalf(const char* fmt, ...) {
	va_list ap;
	va_start(ap, fmt);
	vfprintf(stderr, fmt, ap);
	va_end(ap);
	putc('\n', stderr);
	exit(EXIT_FAILURE);
}

static inline PsslShaderType psbshtype(gl_shader_stage s) {
	switch (s) {
	case MESA_SHADER_VERTEX:
		return PSSL_SHADER_VS;
	case MESA_SHADER_FRAGMENT:
		return PSSL_SHADER_FS;
	case MESA_SHADER_COMPUTE:
		return PSSL_SHADER_CS;
	default:
		fatalf("Unhandled shader type %u", s);
	}
}
static inline GnmShaderType gnmshtype(gl_shader_stage s) {
	switch (s) {
	case MESA_SHADER_VERTEX:
		return GNM_SHADER_VERTEX;
	case MESA_SHADER_FRAGMENT:
		return GNM_SHADER_PIXEL;
	case MESA_SHADER_COMPUTE:
		return GNM_SHADER_COMPUTE;
	default:
		fatalf("Unhandled shader type %u", s);
	}
}
static inline GnmShaderBinaryType shbintype(gl_shader_stage s) {
	switch (s) {
	case MESA_SHADER_VERTEX:
		return GNM_SHB_VS_VS;
	case MESA_SHADER_FRAGMENT:
		return GNM_SHB_PS;
	case MESA_SHADER_COMPUTE:
		return GNM_SHB_CS;
	default:
		fatalf("Unhandled shader type %u", s);
	}
}
static inline uint32_t headershsize(gl_shader_stage s) {
	switch (s) {
	case MESA_SHADER_VERTEX:
		return sizeof(GnmVsShader);
	case MESA_SHADER_FRAGMENT:
		return sizeof(GnmPsShader);
	default:
		fatalf("Unhandled shader type %u", s);
	}
}

static inline uint32_t hashsb(
    const void* code, uint32_t codesize, const GnmShaderBinaryInfo* sb
) {
	static const uint8_t padbytes[8] = {0};
	const uint32_t numpadbytes =
	    (sb->length & 0x7) ? 8 - (sb->length & 0x7) : 0;
	assert(numpadbytes <= sizeof(padbytes));

	uint32_t hash = crc32_sb(code, codesize, crc32_sb_begin());
	hash = crc32_sb(padbytes, numpadbytes, hash);
	hash = crc32_sb(sb, sizeof(*sb) - sizeof(sb->crc32), hash);
	return crc32_sb_end(hash);
}

typedef struct {
	const char* outpath;
	const struct nir_shader* nir;
	const struct radv_shader_info* rinfo;
	const struct radv_shader_args* rargs;
	const struct aco_shader_info* acinfo;
	enum amd_gfx_level gfx_level;
	enum radeon_family family;
	gl_shader_stage stage;
	bool neo;
} BuildContext;

static void buildsb(
    void** bin, const struct ac_shader_config* config, const char* llvm_ir_str,
    unsigned llvm_ir_size, const char* disasm_str, unsigned disasm_size,
    uint32_t* statistics, uint32_t stats_size, uint32_t exec_size,
    const uint32_t* code, uint32_t code_dw
) {
	const BuildContext* ctx = (const BuildContext*)bin;

	struct ac_shader_config realcfg = *config;
	radv_postprocess_binary_config(
	    ctx->gfx_level, ctx->rinfo, ctx->rargs, ctx->stage, &realcfg
	);

	FILE* h = fopen(ctx->outpath, "w");
	if (!h) {
		fatalf("Failed to open output file with %s", strerror(errno));
	}

	uint32_t codesize = code_dw * sizeof(uint32_t);
	if (ctx->nir->info.stage == MESA_SHADER_VERTEX &&
	    ctx->acinfo->vs.has_prolog) {
		codesize += sizeof(uint32_t);
	}

	uint32_t* newcode = malloc(codesize);
	uint32_t* nextcode = newcode;

	// prepend vertex shaders that use vertex input with essentialy is a
	// jump instruction to a fetch "shader"
	// TODO: add option to disable this
	// TODO: mesa mentions a prolog, is that equivalent to a fetch shader?
	if (ctx->nir->info.stage == MESA_SHADER_VERTEX &&
	    ctx->acinfo->vs.has_prolog) {
		// s_swappc_b64 s[0:1], s[0:1]
		newcode[0] = 0xbe802100;
		nextcode += 1;
	}

	memcpy(nextcode, code, code_dw * sizeof(uint32_t));

	uint32_t numinputslots = 0;
	if (ctx->rargs->prolog_inputs.used) {
		numinputslots += 1;
	}
	if (ctx->rargs->ac.vertex_buffers.used) {
		numinputslots += 1;
	}
	if (ctx->rargs->descriptor_sets[0].used) {
		numinputslots += 1;
	}

	uint32_t shspecificsize = headershsize(ctx->stage);
	shspecificsize += numinputslots * sizeof(GnmInputUsageSlot);

	// exclude position as it doesn't count as an export semantic in PSB
	const uint32_t outputswritten =
	    util_bitcount64(ctx->nir->info.outputs_written & ~VARYING_BIT_POS);

	switch (ctx->stage) {
	case MESA_SHADER_VERTEX:
		shspecificsize += util_bitcount64(ctx->nir->info.inputs_read) *
				  sizeof(GnmVertexInputSemantic);
		shspecificsize +=
		    outputswritten * sizeof(GnmVertexExportSemantic);
		break;
	case MESA_SHADER_FRAGMENT:
		shspecificsize += util_bitcount64(ctx->nir->info.inputs_read) *
				  sizeof(GnmPixelInputSemantic);
		break;
	default:
		break;
	}

	// GCN bytecode that comes after the headers must be 4 byte aligned
	const uint32_t alignbytes =
	    ((shspecificsize + 3) & (-4)) - shspecificsize;
	shspecificsize += alignbytes;

	const PsslBinaryHeader psbh = {
	    .vermajor = 0,
	    .verminor = 4,
	    .shadertype = psbshtype(ctx->stage),
	    .codetype = PSSL_CODE_ISA,
	    .compilertype = PSSL_COMPILER_UNSPECIFIED,
	    .codesize = sizeof(GnmShaderFileHeader) + shspecificsize +
			codesize + sizeof(GnmShaderBinaryInfo),
	};
	fwrite(&psbh, 1, sizeof(psbh), h);

	const GnmShaderFileHeader gsfh = {
	    .magic = GNM_SHADER_FILE_HEADER_ID,
	    .vermajor = 7,
	    .verminor = 2,
	    .type = gnmshtype(ctx->stage),
	    .headersizedwords = shspecificsize / 4,
	    .targetgpumodes =
		ctx->neo ? GNM_TARGETGPUMODE_NEO : GNM_TARGETGPUMODE_BASE,
	};
	fwrite(&gsfh, 1, sizeof(gsfh), h);

	switch (ctx->stage) {
	case MESA_SHADER_VERTEX: {
		const uint32_t nparams =
		    MAX2(ctx->rinfo->outinfo.param_exports, 1);
		const uint32_t total_mask = ctx->rinfo->outinfo.clip_dist_mask |
					    ctx->rinfo->outinfo.cull_dist_mask;
		const bool misc_vec_ena =
		    ctx->rinfo->outinfo.writes_pointsize ||
		    ctx->rinfo->outinfo.writes_layer ||
		    ctx->rinfo->outinfo.writes_viewport_index ||
		    ctx->rinfo->outinfo.writes_primitive_shading_rate;

		const GnmVsShader vsh = {
		    .common =
			{
			    .shadersize =
				codesize + sizeof(GnmShaderBinaryInfo),
			    .numinputusageslots = numinputslots,
			},
		    .registers =
			{
			    .spishaderpgmlovs = shspecificsize,
			    .spishaderpgmhivs = 0xffffffff,
			    .spishaderpgmrsrc1vs = realcfg.rsrc1,
			    .spishaderpgmrsrc2vs = realcfg.rsrc2,
			    .spivsoutconfig =
				S_0286C4_VS_EXPORT_COUNT(nparams - 1),
			    .spishaderposformat =
				S_02870C_POS0_EXPORT_FORMAT(
				    V_02870C_SPI_SHADER_4COMP
				) |
				S_02870C_POS1_EXPORT_FORMAT(
				    ctx->rinfo->outinfo.pos_exports > 1
					? V_02870C_SPI_SHADER_4COMP
					: V_02870C_SPI_SHADER_NONE
				) |
				S_02870C_POS2_EXPORT_FORMAT(
				    ctx->rinfo->outinfo.pos_exports > 2
					? V_02870C_SPI_SHADER_4COMP
					: V_02870C_SPI_SHADER_NONE
				) |
				S_02870C_POS3_EXPORT_FORMAT(
				    ctx->rinfo->outinfo.pos_exports > 3
					? V_02870C_SPI_SHADER_4COMP
					: V_02870C_SPI_SHADER_NONE
				),
			    .paclvsoutcntl =
				S_02881C_USE_VTX_POINT_SIZE(
				    ctx->rinfo->outinfo.writes_pointsize
				) |
				S_02881C_USE_VTX_RENDER_TARGET_INDX(
				    ctx->rinfo->outinfo.writes_layer
				) |
				S_02881C_USE_VTX_VIEWPORT_INDX(
				    ctx->rinfo->outinfo.writes_viewport_index
				) |
				S_02881C_USE_VTX_VRS_RATE(
				    ctx->rinfo->outinfo
					.writes_primitive_shading_rate
				) |
				S_02881C_VS_OUT_MISC_VEC_ENA(misc_vec_ena) |
				S_02881C_VS_OUT_MISC_SIDE_BUS_ENA(
				    misc_vec_ena ||
				    (ctx->gfx_level >= GFX10_3 &&
				     ctx->rinfo->outinfo.pos_exports > 1)
				) |
				S_02881C_VS_OUT_CCDIST0_VEC_ENA(
				    (total_mask & 0x0f) != 0
				) |
				S_02881C_VS_OUT_CCDIST1_VEC_ENA(
				    (total_mask & 0xf0) != 0
				) |
				total_mask << 8 |
				ctx->rinfo->outinfo.clip_dist_mask,
			},
		    .numinputsemantics =
			util_bitcount64(ctx->nir->info.inputs_read),
		    // exclude position as it doesn't count as an export
		    // semantic in PSSL
		    .numexportsemantics = outputswritten,
		};
		fwrite(&vsh, 1, sizeof(vsh), h);
		break;
	}
	case MESA_SHADER_FRAGMENT: {
		const bool param_gen = ctx->gfx_level >= GFX11 &&
				       !ctx->rinfo->ps.num_interp &&
				       realcfg.lds_size;

		const GnmPsShader psh = {
		    .common =
			{
			    .shadersize =
				codesize + sizeof(GnmShaderBinaryInfo),
			    .numinputusageslots = numinputslots,
			},
		    .registers =
			{
			    .spishaderpgmlops = shspecificsize,
			    .spishaderpgmhips = 0xffffffff,
			    .spishaderpgmrsrc1ps = realcfg.rsrc1,
			    .spishaderpgmrsrc2ps = realcfg.rsrc2,
			    .spishaderzformat = ac_get_spi_shader_z_format(
				ctx->rinfo->ps.writes_z,
				ctx->rinfo->ps.writes_stencil,
				ctx->rinfo->ps.writes_sample_mask,
				ctx->rinfo->ps.writes_mrt0_alpha
			    ),
			    .spishadercolformat =
				ctx->acinfo->ps.epilog.spi_shader_col_format,
			    .spipsinputena = realcfg.spi_ps_input_ena,
			    .spipsinputaddr = realcfg.spi_ps_input_addr,
			    .spipsincontrol =
				S_0286D8_NUM_INTERP(ctx->rinfo->ps.num_interp) |
				S_0286D8_NUM_PRIM_INTERP(
				    ctx->rinfo->ps.num_prim_interp
				) |
				S_0286D8_PS_W32_EN(
				    ctx->rinfo->wave_size == 32
				) |
				S_0286D8_PARAM_GEN(param_gen),
			    .spibaryccntl = S_0286E0_FRONT_FACE_ALL_BITS(1),
			    .dbshadercontrol = radv_compute_db_shader_control(
				ctx->gfx_level, ctx->family, ctx->rinfo
			    ),
			    .cbshadermask = ac_get_cb_shader_mask(
				ctx->acinfo->ps.epilog.spi_shader_col_format
			    ),
			},
		    .numinputsemantics =
			util_bitcount64(ctx->nir->info.inputs_read),
		};
		fwrite(&psh, 1, sizeof(psh), h);
		break;
	}
	default:
		fatalf("Unhandled shader type %u", ctx->stage);
	}

	// write shader common data
	if (ctx->rargs->prolog_inputs.used) {
		const GnmInputUsageSlot s = {
		    .usagetype = GNM_SHINPUTUSAGE_SUBPTR_FETCHSHADER,
		    .startregister =
			ctx->rargs->ac.args[ctx->rargs->prolog_inputs.arg_index]
			    .offset,
		};
		fwrite(&s, 1, sizeof(s), h);
	}
	if (ctx->rargs->ac.vertex_buffers.used) {
		const GnmInputUsageSlot s = {
		    .usagetype = GNM_SHINPUTUSAGE_PTR_VERTEXBUFFERTABLE,
		    .startregister =
			ctx->rargs->ac
			    .args[ctx->rargs->ac.vertex_buffers.arg_index]
			    .offset,
		};
		fwrite(&s, 1, sizeof(s), h);
	}
	// TODO: have this work with multiple sets
	if (ctx->rargs->descriptor_sets[0].used) {
		const GnmInputUsageSlot s = {
		    .usagetype = GNM_SHINPUTUSAGE_PTR_INDIRECTRESOURCETABLE,
		    .startregister =
			ctx->rargs->ac
			    .args[ctx->rargs->descriptor_sets[0].arg_index]
			    .offset,
		};
		fwrite(&s, 1, sizeof(s), h);
	}

	switch (ctx->stage) {
	case MESA_SHADER_VERTEX:
		for (uint32_t i = 0;
		     i < util_bitcount64(ctx->nir->info.inputs_read); i += 1) {
			const GnmVertexInputSemantic input = {
			    .semantic = i,
			    .vgpr =
				ctx->rargs->ac
				    .args[ctx->rargs->vs_inputs[i].arg_index]
				    .offset,
			    .sizeinelements =
				ctx->rargs->ac
				    .args[ctx->rargs->vs_inputs[i].arg_index]
				    .size,
			};
			fwrite(&input, 1, sizeof(input), h);
		}
		for (uint32_t i = 0; i < outputswritten; i += 1) {
			// VS exports/PS inputs semantic index seems to start
			// at 15. this is to be compatible with official SDK
			// shaders
			// TODO: make sure this is the case
			const GnmVertexExportSemantic out = {
			    .semantic = 15 + i,
			    .outindex = i,
			    .exportf16 = 0,
			};
			fwrite(&out, 1, sizeof(out), h);
		}
		break;
	case MESA_SHADER_FRAGMENT:
		for (uint32_t i = 0;
		     i < util_bitcount64(ctx->nir->info.inputs_read); i += 1) {
			// VS exports/PS inputs semantic index seems to start
			// at 15. this is to be compatible with official SDK
			// shaders
			// TODO: make sure this is the case
			const GnmPixelInputSemantic input = {
			    .semantic = 15 + i,
			    // TODO: do other values need to be filled?
			};
			fwrite(&input, 1, sizeof(input), h);
		}
		break;
	default:
		break;
	}

	// alignment padding
	for (uint32_t i = 0; i < alignbytes; i += 1) {
		uint8_t val = 0;
		fwrite(&val, 1, sizeof(val), h);
	}

	// shader code
	fwrite(newcode, 1, codesize, h);

	GnmShaderBinaryInfo bininfo = {
	    .signature = GNM_SHADER_BINARY_INFO_MAGIC,
	    .version = 7,

	    .ispsslcg = 1,
	    .type = shbintype(ctx->stage),
	    .length = codesize,
	};
	bininfo.crc32 = hashsb(newcode, codesize, &bininfo);
	fwrite(&bininfo, 1, sizeof(bininfo), h);

	const PsslBinaryParamInfo paraminfo = {0};
	fwrite(&paraminfo, 1, sizeof(paraminfo), h);

	free(newcode);
	fclose(h);
}

int main(int argc, char** argv) {
	const CmdOptions opts = parsecmdoptions(argc, argv);

	if (opts.showhelp) {
		showhelp();
		return EXIT_SUCCESS;
	}

	if (!opts.inputfile) {
		fatal("Please pass an input file");
	}
	if (!opts.outputfile) {
		fatal("Please pass an output file");
	}
	if (opts.stage == MESA_SHADER_NONE) {
		fatal("Please pass a valid shader stage");
	}

	FILE* inputhandle = fopen(opts.inputfile, "r");
	if (!inputhandle) {
		fatalf("Failed to input file with %s", strerror(errno));
	}

	fseek(inputhandle, 0, SEEK_END);
	size_t inputlen = ftell(inputhandle);
	fseek(inputhandle, 0, SEEK_SET);

	void* input = malloc(inputlen);
	if (!input) {
		abort();
	}

	if (fread(input, 1, inputlen, inputhandle) != inputlen) {
		fatalf("Failed to read input file with %s", strerror(errno));
	}

	fclose(inputhandle);

	// GFX7 is Sea Islands family, used in base PS4 model
	// GFX8 are Volcanic Islands/Polaris, used in NEO PS4
	const enum amd_gfx_level gfxlevel = opts.neo ? GFX8 : GFX7;
	// these family values are guesses,
	// and shouldn't alter the resulting assembly at all
	const enum radeon_family chipfamily =
	    opts.neo ? CHIP_TONGA : CHIP_KAVERI;

	glsl_type_singleton_init_or_ref();

	const bool optimisations_disabled = !opts.optimise;

	const bool has_accelerated_dot_product =
	    chipfamily == CHIP_VEGA20 ||
	    (chipfamily >= CHIP_MI100 && chipfamily != CHIP_NAVI10);
	const nir_shader_compiler_options nir_options = {
	    .vertex_id_zero_based = true,
	    .lower_scmp = true,
	    .lower_flrp16 = true,
	    .lower_flrp32 = true,
	    .lower_flrp64 = true,
	    .lower_device_index_to_zero = true,
	    .lower_fdiv = true,
	    .lower_fmod = true,
	    .lower_ineg = true,
	    .lower_bitfield_insert_to_bitfield_select = true,
	    .lower_bitfield_extract = true,
	    .lower_pack_snorm_4x8 = true,
	    .lower_pack_unorm_4x8 = true,
	    .lower_pack_half_2x16 = true,
	    .lower_pack_64_2x32 = true,
	    .lower_pack_64_4x16 = true,
	    .lower_pack_32_2x16 = true,
	    .lower_unpack_snorm_2x16 = true,
	    .lower_unpack_snorm_4x8 = true,
	    .lower_unpack_unorm_2x16 = true,
	    .lower_unpack_unorm_4x8 = true,
	    .lower_unpack_half_2x16 = true,
	    .lower_ffma16 = gfxlevel < GFX9,
	    .lower_ffma32 = gfxlevel < GFX10_3,
	    .lower_ffma64 = false,
	    .lower_fpow = true,
	    .lower_mul_2x32_64 = true,
	    .lower_rotate = true,
	    .lower_iadd_sat = gfxlevel <= GFX8,
	    .lower_hadd = true,
	    .lower_mul_32x16 = true,
	    .lower_uclz = true,
	    .has_fsub = true,
	    .has_isub = true,
	    .has_sdot_4x8 = has_accelerated_dot_product,
	    .has_sudot_4x8 = has_accelerated_dot_product && gfxlevel >= GFX11,
	    .has_udot_4x8 = has_accelerated_dot_product,
	    .has_dot_2x16 = has_accelerated_dot_product && gfxlevel < GFX11,
	    .has_find_msb_rev = true,
	    .has_pack_half_2x16_rtz = true,
	    .use_scoped_barrier = true,
	    .has_fmulz = true,
	    .max_unroll_iterations = 32,
	    .max_unroll_iterations_aggressive = 128,
	    .use_interpolated_input_intrinsics = true,
	    .vectorize_vec2_16bit = true,
	    /* nir_lower_int64() isn't actually called for the LLVM backend,
	     * but this helps the loop unrolling heuristics. */
	    .lower_int64_options = nir_lower_imul64 | nir_lower_imul_high64 |
				   nir_lower_imul_2x32_64 | nir_lower_divmod64 |
				   nir_lower_minmax64 | nir_lower_iabs64 |
				   nir_lower_iadd_sat64,
	    .lower_doubles_options = nir_lower_drcp | nir_lower_dsqrt |
				     nir_lower_drsq | nir_lower_ddiv,
	    .divergence_analysis_options = nir_divergence_view_index_uniform,
	};
	nir_shader* nir = radv_shader_spirv_to_nir(
	    gfxlevel, input, inputlen, opts.stage, &nir_options,
	    opts.entrypoint, optimisations_disabled
	);

	if (!nir) {
		fatal("SPIRV to NIR compilation failed");
	}

	if (opts.verbose) {
		puts("========================");
		puts("BEFORE NIR OPTIMISATIONS");
		puts("========================");
		nir_print_shader(nir, stdout);
	}

	radv_link_shader(nir);

	radv_optimize_nir(nir, optimisations_disabled);

	/* Gather info again, information such as outputs_read can be
	 * out-of-date. */
	nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));
	radv_nir_lower_io(nir);

	if (opts.verbose) {
		puts("=======================");
		puts("AFTER NIR OPTIMISATIONS");
		puts("=======================");
		nir_print_shader(nir, stdout);
	}

	const struct aco_compiler_options acopts = {
	    .dump_preoptir = opts.verbose,
	    .has_ls_vgpr_init_bug =
		chipfamily == CHIP_VEGA10 || chipfamily == CHIP_RAVEN,
	    .load_grid_size_from_user_sgpr = gfxlevel >= GFX10_3,
	    .family = chipfamily,
	    .gfx_level = gfxlevel,
	};

	struct radv_shader_info rshinfo = {0};
	radv_nir_shader_info_init(&rshinfo);

	radv_nir_shader_info_pass(
	    gfxlevel, chipfamily, nir, MESA_SHADER_NONE, false, &rshinfo
	);

	struct radv_shader_args rshargs = {0};
	radv_declare_shader_args(
	    gfxlevel, &rshinfo, opts.stage, MESA_SHADER_NONE, &rshargs
	);

	rshinfo.user_sgprs_locs = rshargs.user_sgprs_locs;
	rshinfo.inline_push_constant_mask = rshargs.ac.inline_push_const_mask;

	radv_postprocess_nir(
	    gfxlevel, chipfamily, nir, &rshargs, &rshinfo,
	    optimisations_disabled
	);

	const struct radv_pipeline_key pipekey = {
	    .ps =
		{
		    .epilog =
			{
			    // TODO: user option for mrt format
			    .spi_shader_col_format =
				V_028714_SPI_SHADER_FP16_ABGR,
			    // TODO: another option to select between 8 and 10
			    // bit colors?
			    // is that even supported by the PS Quadruple?
			    .color_is_int8 = 0xff,
			},
		    .has_epilog = false,
		},
	};
	struct aco_shader_info acinfo = {0};
	radv_aco_convert_shader_info(&acinfo, &rshinfo, &rshargs, &pipekey);

	const BuildContext buildctx = {
	    .outpath = opts.outputfile,
	    .rinfo = &rshinfo,
	    .rargs = &rshargs,
	    .nir = nir,
	    .acinfo = &acinfo,
	    .gfx_level = gfxlevel,
	    .family = chipfamily,
	    .stage = opts.stage,
	    .neo = opts.neo,
	};
	aco_compile_shader(
	    &acopts, &acinfo, 1, &nir, &rshargs.ac, &buildsb, (void**)&buildctx
	);

	glsl_type_singleton_decref();

	return EXIT_SUCCESS;
}
