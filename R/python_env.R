#' Whether the NumPyro / JAX engine is available (setup_numpyro_env(check_only = TRUE))
#' @noRd
check_numpyro_available <- function(device = "auto") {
  device <- match.arg(device, c("auto", "metal", "cuda", "cpu"))
  if (!requireNamespace("reticulate", quietly = TRUE)) {
    cli::cli_alert_warning("Package {.pkg reticulate} is not installed.")
    return(FALSE)
  }

  if (device == "cpu" || (device == "auto" && Sys.info()["sysname"] == "Darwin")) {
    if (!nzchar(Sys.getenv("JAX_PLATFORMS"))) {
      old_plat <- Sys.getenv("JAX_PLATFORMS", unset = NA)
      on.exit(
        {
          if (is.na(old_plat) || !nzchar(old_plat)) {
            Sys.unsetenv("JAX_PLATFORMS")
          } else {
            Sys.setenv(JAX_PLATFORMS = old_plat)
          }
        },
        add = TRUE
      )
      Sys.setenv(JAX_PLATFORMS = "cpu")
    }
  }

  if (!reticulate::py_available()) {
    # Only look where a Python for this engine can have been configured; a full
    # discovery of the system's Pythons is slow (about 20 s on Windows) and is
    # not needed to answer "is the engine set up?".
    env_py <- nzchar(Sys.getenv("RETICULATE_PYTHON")) || nzchar(Sys.getenv("RETICULATE_PYTHON_ENV"))
    has_venv <- isTRUE(tryCatch(reticulate::virtualenv_exists("r-numpyro-gpu"), error = function(e) FALSE))
    has_conda <- !has_venv && nzchar(Sys.which("conda")) &&
      isTRUE(tryCatch(reticulate::condaenv_exists("r-numpyro-gpu"), error = function(e) FALSE))
    if (!env_py && !has_venv && !has_conda) {
      return(FALSE)
    }
    if (!env_py) {
      if (has_venv) {
        try(reticulate::use_virtualenv("r-numpyro-gpu", required = FALSE), silent = TRUE)
      } else {
        try(reticulate::use_condaenv("r-numpyro-gpu", required = FALSE), silent = TRUE)
      }
    }
    # A check must not download anything: without this, reticulate (>= 1.41)
    # provisions a 'uv'-managed Python into the user cache when none is configured.
    if (is.na(Sys.getenv("RETICULATE_USE_MANAGED_VENV", unset = NA))) {
      Sys.setenv(RETICULATE_USE_MANAGED_VENV = "no")
      on.exit(Sys.unsetenv("RETICULATE_USE_MANAGED_VENV"), add = TRUE)
    }
  }

  has_np <- tryCatch(reticulate::py_module_available("numpyro"), error = function(e) FALSE)
  has_jax <- tryCatch(reticulate::py_module_available("jax"), error = function(e) FALSE)
  if (!has_np || !has_jax) {
    return(FALSE)
  }

  tryCatch(
    {
      jax <- reticulate::import("jax")
      devs <- jax$devices()
      cli::cli_alert_success("JAX devices found: {paste(vapply(devs, as.character, character(1)), collapse = ', ')}")
      TRUE
    },
    error = function(e) {
      FALSE
    }
  )
}

#' Set up, or check, the Python environment for the NumPyro / JAX engine
#'
#' Creates (or updates) a Python environment with \code{jax} and \code{numpyro} for
#' \code{jax_engine()} and activates it for \pkg{reticulate}. With
#' \code{check_only = TRUE} it only checks that the engine can run, and installs nothing.
#'
#' @details
#' The pinned \code{jaxlib} builds exist for Python 3.10 to 3.13 only, so the environment is
#' built on a Python of those versions: \code{reticulate::virtualenv_starter(">=3.10,<3.14")}
#' for a virtualenv (the newest such Python found), Python 3.12 for a conda environment. When
#' none is installed, the function stops and suggests
#' \code{reticulate::install_python(version = "3.12")}. An existing environment of the same name
#' is updated if its Python is supported; otherwise the function stops and tells how to remove
#' it, since \pkg{reticulate} would otherwise reuse it as it is.
#'
#' \code{device = "cuda"} needs Linux (JAX publishes CUDA builds for Linux only; on Windows use
#' WSL2), and \code{device = "metal"} needs macOS. With \code{device = "auto"}, CUDA is chosen
#' only on Linux with \code{nvidia-smi} on the \code{PATH}, and the CPU otherwise (with a
#' message when an NVIDIA GPU is found on Windows). On an Intel
#' Mac the CPU build is \code{jax==0.4.34}, the version the Metal pins use, because
#' \code{jaxlib} 0.5.0 has no build for macOS x86_64.
#'
#' If Python was already initialised in the R session with another interpreter (RStudio may do
#' this), the environment is created but cannot be activated: the function warns, and the
#' engine can be used after restarting R.
#'
#' The check (\code{check_only = TRUE}) needs the package \pkg{reticulate} and a Python with the
#' modules \code{jax} and \code{numpyro}. It uses the Python already initialised in the session,
#' otherwise the one named by the environment variables \code{RETICULATE_PYTHON} or
#' \code{RETICULATE_PYTHON_ENV}, otherwise the \code{r-numpyro-gpu} environment created by
#' this function (virtualenv, or conda when \code{conda} is on the \code{PATH}). When none of
#' these exists it returns \code{FALSE} at once, without searching the system for other
#' Python installations (which can take tens of seconds on some platforms). To use another
#' Python, set \code{RETICULATE_PYTHON}, or select it with \code{reticulate::use_python()} and
#' initialise it (e.g. \code{reticulate::py_config()}) before the check. The check never
#' installs or downloads anything: the managed ('uv') Python of \pkg{reticulate} is not
#' provisioned unless the \code{RETICULATE_USE_MANAGED_VENV} environment variable is set.
#'
#' @param envname Name of the conda or virtualenv environment. Default \code{"r-numpyro-gpu"}.
#' @param method \code{"auto"} (virtualenv), \code{"virtualenv"}, or \code{"conda"}.
#' @param device \code{"auto"} (CUDA on Linux if \code{nvidia-smi} is found, otherwise CPU),
#'   \code{"metal"} (Apple Silicon), \code{"cuda"} (NVIDIA, Linux only), or \code{"cpu"}.
#'   Versions are pinned to tested combinations: \code{jax==0.5.0} and \code{numpyro==0.19.0}
#'   for CPU/CUDA; \code{jax==0.4.34}, \code{jaxlib==0.4.34}, \code{jax-metal==0.1.1} for
#'   Metal (and \code{jax==0.4.34} for the CPU of an Intel Mac). With \code{check_only = TRUE},
#'   the device to check (\code{"auto"} uses the CPU on macOS).
#' @param check_only Logical; only check whether the engine can run (see Details), without
#'   installing anything. Default \code{FALSE}.
#' @return Invisible logical \code{TRUE} upon successful setup; with \code{check_only = TRUE},
#'   a logical telling whether the engine is available.
#' @seealso \code{\link{jax_engine}}, \code{\link{hb_area}}
#' @examples
#' setup_numpyro_env(check_only = TRUE)
#' \dontrun{
#' setup_numpyro_env(device = "auto")
#' }
#' @export
setup_numpyro_env <- function(envname = "r-numpyro-gpu", method = "auto", device = "auto",
                              check_only = FALSE) {
  if (isTRUE(check_only)) {
    return(check_numpyro_available(device = device))
  }
  if (!requireNamespace("reticulate", quietly = TRUE)) {
    cli::cli_abort("Package {.pkg reticulate} is required. Install it with {.code install.packages(\"reticulate\")}.")
  }
  if (utils::packageVersion("reticulate") < "1.31") {
    cli::cli_abort("{.fn setup_numpyro_env} needs {.pkg reticulate} 1.31 or later. Update it with {.code install.packages(\"reticulate\")}.")
  }
  method <- match.arg(method, c("auto", "virtualenv", "conda"))
  device <- match.arg(device, c("auto", "metal", "cuda", "cpu"))
  if (method == "auto") method <- "virtualenv"

  platform <- .numpyro_platform()
  device <- .resolve_numpyro_device(device, platform)
  pkgs <- .numpyro_pkgs(device, platform)

  cli::cli_h2("Configuring NumPyro environment for target device: {.val {device}}")

  if (method == "conda") {
    exists <- reticulate::condaenv_exists(envname)
    if (exists) .check_env_python(envname, reticulate::conda_python(envname), method)
    py_label <- "Python 3.12"
  } else {
    exists <- reticulate::virtualenv_exists(envname)
    if (exists) {
      .check_env_python(envname, reticulate::virtualenv_python(envname), method)
      py_label <- paste("Python", .python_version(reticulate::virtualenv_python(envname)))
    } else {
      starter <- reticulate::virtualenv_starter(.numpyro_python_range)
      if (is.null(starter)) {
        cli::cli_abort(c(
          "No Python 3.10 to 3.13 was found; the pinned {.pkg jaxlib} has no build for other versions.",
          "i" = "Install one with {.code reticulate::install_python(version = \"3.12\")} (or from {.url https://www.python.org}) and run {.fn setup_numpyro_env} again."
        ))
      }
      py_label <- paste("Python", .python_version(starter))
    }
  }

  cli::cli_alert_info("Creating/updating {method} environment {.val {envname}} with: {paste(pkgs, collapse = ', ')}")
  tryCatch(
    {
      if (method == "conda") {
        if (!exists) reticulate::conda_create(envname, python_version = "3.12")
        reticulate::conda_install(envname, packages = pkgs, pip = TRUE)
      } else {
        if (!exists) reticulate::virtualenv_create(envname, python = starter)
        reticulate::virtualenv_install(envname, packages = pkgs)
      }
    },
    error = function(e) {
      cli::cli_abort(c(
        "Installing {.pkg jax} and {.pkg numpyro} into {.val {envname}} failed ({py_label}, {platform$sysname} {platform$machine}).",
        "i" = "If pip found no matching distribution, the Python version or platform has no {.pkg jaxlib} build; behind a proxy, pip may not reach PyPI."
      ), parent = e)
    }
  )

  activated <- tryCatch(
    {
      if (method == "conda") {
        reticulate::use_condaenv(envname, required = TRUE)
      } else {
        reticulate::use_virtualenv(envname, required = TRUE)
      }
      TRUE
    },
    error = function(e) {
      cli::cli_warn(c(
        "Environment {.val {envname}} is ready but could not be activated in this R session.",
        "i" = "Python was probably initialised already with another interpreter: {conditionMessage(e)}",
        "i" = "Restart R, then check with {.code setup_numpyro_env(check_only = TRUE)}."
      ))
      FALSE
    }
  )

  if (activated) cli::cli_alert_success("NumPyro environment successfully configured!")
  invisible(TRUE)
}

# Python versions with builds of the pinned jaxlib (cp310 to cp313 wheels)
.numpyro_python_range <- ">=3.10,<3.14"

#' Operating system, CPU architecture and NVIDIA driver of this machine
#' @noRd
.numpyro_platform <- function() {
  info <- Sys.info()
  list(
    sysname = unname(info[["sysname"]]),
    machine = unname(info[["machine"]]),
    has_nvidia = nzchar(Sys.which("nvidia-smi"))
  )
}

#' Resolve device = "auto" and reject devices that JAX does not build for the platform
#' @noRd
.resolve_numpyro_device <- function(device, platform) {
  if (device == "auto") {
    # Not "metal" on Apple Silicon: NUTS on Metal is slower than on the CPU. CUDA builds of
    # jax exist for Linux only, so a GPU on Windows still gets the CPU build.
    if (platform$has_nvidia && platform$sysname == "Windows") {
      cli::cli_alert_info(c(
        "NVIDIA GPU found, but JAX has no CUDA build for Windows: using the CPU. ",
        "For the GPU, run R inside WSL2 and use {.code device = \"cuda\"}."
      ))
    }
    return(if (platform$sysname == "Linux" && platform$has_nvidia) "cuda" else "cpu")
  }
  if (device == "cuda" && platform$sysname != "Linux") {
    cli::cli_abort(c(
      "{.code device = \"cuda\"} needs Linux: JAX publishes CUDA builds for Linux only.",
      "i" = "On Windows, run R inside WSL2 for the GPU, or use {.code device = \"cpu\"}."
    ))
  }
  if (device == "metal" && platform$sysname != "Darwin") {
    cli::cli_abort("{.code device = \"metal\"} needs macOS (jax-metal).")
  }
  device
}

#' Pinned Python packages for a device and platform
#' @noRd
.numpyro_pkgs <- function(device, platform) {
  # Pinned, tested combinations. jax-metal 0.1.1 (its last release) is built for
  # jax/jaxlib 0.4.34; unpinned installs pull a jax it cannot load. jaxlib 0.5.0 has
  # no macOS x86_64 build, so an Intel Mac uses the same 0.4.34 pins on the CPU.
  pkgs <- c("numpy", "scipy", "numpyro==0.19.0")
  if (device == "metal") {
    c(pkgs, "jax==0.4.34", "jaxlib==0.4.34", "jax-metal==0.1.1")
  } else if (device == "cuda") {
    c(pkgs, "jax[cuda12]==0.5.0")
  } else if (platform$sysname == "Darwin" && platform$machine == "x86_64") {
    c(pkgs, "jax==0.4.34", "jaxlib==0.4.34")
  } else {
    c(pkgs, "jax==0.5.0", "jaxlib==0.5.0")
  }
}

#' Version of a Python executable (NA if it cannot be run)
#' @noRd
.python_version <- function(python) {
  out <- tryCatch(
    suppressWarnings(system2(python, "-EV", stdout = TRUE, stderr = TRUE)),
    error = function(e) character()
  )
  out <- grep("^Python ", out, value = TRUE)
  if (!length(out)) {
    return(numeric_version(NA_character_, strict = FALSE))
  }
  numeric_version(sub("\\+.*$", "", substring(out[1], 8L)), strict = FALSE)
}

#' Stop when an existing environment runs a Python the pinned jaxlib does not support
#' @noRd
.check_env_python <- function(envname, python, method) {
  v <- .python_version(python)
  if (is.na(v) || v < "3.10" || v >= "3.14") {
    remove <- if (method == "conda") "conda_remove" else "virtualenv_remove"
    cli::cli_abort(c(
      "Environment {.val {envname}} uses Python {if (is.na(v)) 'of unknown version' else as.character(v)}; the pinned {.pkg jaxlib} needs Python 3.10 to 3.13.",
      "i" = "Remove it with {.code reticulate::{remove}(\"{envname}\")} and run {.fn setup_numpyro_env} again, or choose another {.arg envname}."
    ))
  }
  invisible(v)
}

#' Load the Python NumPyro backend shipped in inst/python
#' @noRd
.get_numpyro_backend <- function(device = "auto") {
  if (!check_numpyro_available(device = device)) {
    cli::cli_abort(c(
      "{.code engine = \"jax\"} needs Python with {.pkg jax} and {.pkg numpyro}, which were not found.",
      "i" = "Run {.code setup_numpyro_env(device = \"{device}\")} or configure a Python environment with jax and numpyro for {.pkg reticulate}."
    ))
  }

  candidates <- c(
    system.file("python", "hb_area_numpyro.py", package = "fastsae"),
    Sys.getenv("FASTSAE_PYTHON_PATH", "")
  )
  candidates <- candidates[nzchar(candidates) & file.exists(candidates)]
  if (length(candidates) == 0) {
    cli::cli_abort("Backend script {.file hb_area_numpyro.py} not found. Reinstall {.pkg fastsae}.")
  }

  reticulate::import_from_path("hb_area_numpyro", path = dirname(candidates[1]))
}

#' Warn when an explicitly requested accelerator was not used
#' @noRd
.warn_device_fallback <- function(device, device_used) {
  if (device == "metal" && grepl("fallback", as.character(device_used))) {
    cli::cli_warn(c(
      "The Metal backend could not compile the model; sampling ran on CPU.",
      "i" = "jax-metal does not implement every JAX operation. Check the installation with {.code setup_numpyro_env(device = 'metal')}."
    ))
  } else if (device %in% c("metal", "cuda") && !grepl(device, as.character(device_used), ignore.case = TRUE)) {
    cli::cli_warn(c(
      "Requested {.code device = '{device}'} is not available to JAX in this session; sampling ran on {.val {device_used}}.",
      "i" = "JAX fixes its platforms when first used in an R session: restart R and request {.val {device}} first, or check the installation with {.code setup_numpyro_env(device = '{device}')}."
    ))
  }
  invisible(NULL)
}
