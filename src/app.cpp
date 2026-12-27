// ============================================================================
// app.cpp — the interactive wind tunnel (see app.hpp)
// ============================================================================

#include "app.hpp"

#include <GLFW/glfw3.h>
#include <VkBootstrap.h>
#include <imgui.h>
#include <imgui_impl_glfw.h>
#include <imgui_impl_vulkan.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <ctime>
#include <cstring>
#include <filesystem>
#include <stb_image_write.h>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <commdlg.h>
#endif

namespace wt {

namespace {

constexpr size_t kHistory = 240;

void push(std::deque<float>& h, float v) {
    h.push_back(v);
    if (h.size() > kHistory) h.pop_front();
}

// Same colour maps as render.comp, for the colour bar.
ImU32 turboColour(float t) {
    t = std::clamp(t, 0.f, 1.f);
    const float t2 = t*t, t3 = t2*t, t4 = t2*t2, t5 = t4*t;
    const float r = 0.13572138f + 4.61539260f*t - 42.66032258f*t2 + 132.13108234f*t3 - 152.94239396f*t4 + 59.28637943f*t5;
    const float g = 0.09140261f + 2.19418839f*t + 4.84296658f*t2 - 14.18503333f*t3 + 4.27729857f*t4 + 2.82956604f*t5;
    const float b = 0.10667330f + 12.64194608f*t - 60.58204836f*t2 + 110.36276771f*t3 - 89.90310912f*t4 + 27.34824973f*t5;
    return ImGui::ColorConvertFloat4ToU32({std::clamp(r, 0.f, 1.f), std::clamp(g, 0.f, 1.f), std::clamp(b, 0.f, 1.f), 1.f});
}
ImU32 divergingColour(float t) {
    t = std::clamp(t, 0.f, 1.f);
    const ImVec4 lo{0.23f, 0.30f, 0.75f, 1}, mid{0.87f, 0.87f, 0.87f, 1}, hi{0.71f, 0.02f, 0.15f, 1};
    auto mix = [](ImVec4 a, ImVec4 b, float s) {
        return ImVec4{a.x + (b.x - a.x)*s, a.y + (b.y - a.y)*s, a.z + (b.z - a.z)*s, 1};
    };
    return ImGui::ColorConvertFloat4ToU32(t < 0.5f ? mix(lo, mid, t*2) : mix(mid, hi, t*2 - 1));
}

std::string formatSi(double v, const char* unit) {
    char buf[64];
    const double a = std::abs(v);
    const char* sep = *unit ? " " : "";
    if (a != 0 && (a < 1e-2 || a >= 1e5)) std::snprintf(buf, sizeof buf, "%.2e%s%s", v, sep, unit);
    else std::snprintf(buf, sizeof buf, "%.3g%s%s", v, sep, unit);
    return buf;
}

#ifdef _WIN32
std::string openModelDialog(GLFWwindow*) {
    wchar_t file[MAX_PATH] = L"";
    OPENFILENAMEW ofn{};
    ofn.lStructSize = sizeof ofn;
    ofn.lpstrFilter = L"3D models\0*.stl;*.obj;*.gltf;*.glb;*.fbx;*.ply;*.3mf;*.dae\0All files\0*.*\0";
    ofn.lpstrFile = file;
    ofn.nMaxFile = MAX_PATH;
    ofn.Flags = OFN_FILEMUSTEXIST | OFN_NOCHANGEDIR;
    if (!GetOpenFileNameW(&ofn)) return {};
    const int n = WideCharToMultiByte(CP_UTF8, 0, file, -1, nullptr, 0, nullptr, nullptr);
    std::string out(size_t(std::max(n - 1, 0)), '\0');
    WideCharToMultiByte(CP_UTF8, 0, file, -1, out.data(), n, nullptr, nullptr);
    return out;
}
#endif

} // namespace

// ─── Setup ──────────────────────────────────────────────────────────────────

int App::run(const StartSetup& setup) {
    precision_     = setup.precision;
    gridIndex_     = std::clamp(setup.preset, 0, int(std::size(kGrids)) - 1);
    capturePath_   = setup.capturePath;
    captureFrames_ = setup.captureFrames;
    body_.shape    = setup.shape;
    body_.pitch    = setup.pitch;
    wallModel_     = body_.shape == Shape::Wing;
    view_.mode3d   = setup.view3d;
    view_.field    = setup.field;
    startZoom_     = setup.zoom;
    speed_         = setup.speed;
    road_          = setup.road;
    flowModel_     = setup.flowModel;
    regime_        = setup.regime;
    refineLevels_  = std::clamp(setup.refine, 0, Renderer::kLevels - 1);
    initWindow();
    ctx_.init(window_);
    initSwapchain();
    for (auto& f : frames_) {
        VkCommandPoolCreateInfo cp{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        cp.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        cp.queueFamilyIndex = ctx_.family;
        gpu::check(vkCreateCommandPool(ctx_.device, &cp, nullptr, &f.pool), "frame pool");
        VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        ai.commandPool = f.pool;
        ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        ai.commandBufferCount = 1;
        gpu::check(vkAllocateCommandBuffers(ctx_.device, &ai, &f.cmd), "frame command buffer");
        VkFenceCreateInfo fi{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        fi.flags = VK_FENCE_CREATE_SIGNALED_BIT;
        gpu::check(vkCreateFence(ctx_.device, &fi, nullptr, &f.fence), "frame fence");
        VkSemaphoreCreateInfo si{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
        gpu::check(vkCreateSemaphore(ctx_.device, &si, nullptr, &f.acquired), "frame semaphore");
    }
    if (!setup.uiTestDir.empty()) {
        // The test drops the model itself, part way through.
        uiTest_ = std::make_unique<UiTest>(setup.uiTestDir);
        uiTest_->buildScenario(setup.meshPath);
    }
    initImGui();
    geometry_.create(ctx_);
    renderer_.create(ctx_);
    rebuildSolver();
    if (!uiTest_ && !setup.meshPath.empty()) loadMeshFile(setup.meshPath);
    if (setup.realtime) {
        // No throughput measured yet: plan with a typical figure; the pacing
        // check refits within a few seconds if it was optimistic.
        realtime_ = true;
        savedGridIndex_ = gridIndex_;
        savedBody_ = body_;
        planRealtime(8e9);
        rebuildRequested_ = true;
    }

    while (!glfwWindowShouldClose(window_)) frame();

    vkDeviceWaitIdle(ctx_.device);
    ctx_.destroyBuffer(captureBuf_);
    renderer_.destroy();
    geometry_.destroy();
    solver_.destroy();
    ImGui_ImplVulkan_Shutdown();
    ImGui_ImplGlfw_Shutdown();
    ImGui::DestroyContext();
    for (auto& f : frames_) {
        vkDestroySemaphore(ctx_.device, f.acquired, nullptr);
        vkDestroyFence(ctx_.device, f.fence, nullptr);
        vkDestroyCommandPool(ctx_.device, f.pool, nullptr);
    }
    destroySwapchain();
    ctx_.destroy();
    glfwDestroyWindow(window_);
    glfwTerminate();
    return uiTest_ ? uiTest_->result() : 0;
}

void App::initWindow() {
    if (!glfwInit()) throw std::runtime_error("GLFW init failed");
    glfwWindowHint(GLFW_CLIENT_API, GLFW_NO_API);
    glfwWindowHint(GLFW_MAXIMIZED, GLFW_TRUE);
    window_ = glfwCreateWindow(1600, 960, "Wind Tunnel v3", nullptr, nullptr);
    if (!window_) throw std::runtime_error("window creation failed");
    glfwSetWindowUserPointer(window_, this);
    glfwSetDropCallback(window_, [](GLFWwindow* w, int count, const char** paths) {
        if (count > 0) static_cast<App*>(glfwGetWindowUserPointer(w))->loadMeshFile(paths[0]);
    });
    glfwSetFramebufferSizeCallback(window_, [](GLFWwindow* w, int, int) {
        static_cast<App*>(glfwGetWindowUserPointer(w))->swapDirty_ = true;
    });
}

void App::initSwapchain() {
    int w = 0, h = 0;
    glfwGetFramebufferSize(window_, &w, &h);
    vkb::SwapchainBuilder sb(ctx_.phys, ctx_.device, ctx_.surface);
    auto sc = sb.set_desired_format({VK_FORMAT_B8G8R8A8_UNORM, VK_COLOR_SPACE_SRGB_NONLINEAR_KHR})
                .set_desired_present_mode(VK_PRESENT_MODE_MAILBOX_KHR)
                .add_fallback_present_mode(VK_PRESENT_MODE_FIFO_KHR)
                .set_desired_extent(uint32_t(w), uint32_t(h))
                .set_image_usage_flags(VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT)
                .set_old_swapchain(swapchain_)
                .build();
    if (!sc) throw std::runtime_error("swapchain: " + sc.error().message());
    if (swapchain_) destroySwapchain();
    swapchain_  = sc->swapchain;
    swapFormat_ = sc->image_format;
    swapExtent_ = sc->extent;
    swapImages_ = sc->get_images().value();
    swapViews_  = sc->get_image_views().value();
    renderDone_.resize(swapImages_.size());
    for (auto& s : renderDone_) {
        VkSemaphoreCreateInfo si{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
        gpu::check(vkCreateSemaphore(ctx_.device, &si, nullptr, &s), "present semaphore");
    }
}

void App::destroySwapchain() {
    for (auto v : swapViews_) vkDestroyImageView(ctx_.device, v, nullptr);
    for (auto s : renderDone_) vkDestroySemaphore(ctx_.device, s, nullptr);
    swapViews_.clear(); renderDone_.clear(); swapImages_.clear();
    vkDestroySwapchainKHR(ctx_.device, swapchain_, nullptr);
    swapchain_ = VK_NULL_HANDLE;
}

void App::initImGui() {
    ImGui::CreateContext();
    ImGuiIO& io = ImGui::GetIO();
    io.IniFilename = nullptr;
    float sx = 1, sy = 1;
    glfwGetWindowContentScale(window_, &sx, &sy);
    const float scale = std::max(sx, 1.f);

    ImGui::StyleColorsDark();
    ImGuiStyle& st = ImGui::GetStyle();
    st.WindowRounding = 0; st.FrameRounding = 3; st.GrabRounding = 3;
    st.WindowBorderSize = 0; st.FramePadding = {6, 4}; st.ItemSpacing = {8, 6};
    st.Colors[ImGuiCol_WindowBg] = {0.09f, 0.10f, 0.12f, 1};
    st.Colors[ImGuiCol_Header]   = {0.18f, 0.32f, 0.48f, 0.8f};
    st.ScaleAllSizes(scale);

    const char* fonts[] = {"C:/Windows/Fonts/segoeui.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
                           "/usr/share/fonts/TTF/DejaVuSans.ttf"};
    for (const char* f : fonts)
        if (std::filesystem::exists(f)) { io.Fonts->AddFontFromFileTTF(f, 16.f * scale); break; }

    // The UI test drives the app itself: real mouse and keyboard events stay out.
    ImGui_ImplGlfw_InitForVulkan(window_, !uiTest_);
    ImGui_ImplVulkan_InitInfo ii{};
    ii.ApiVersion         = VK_API_VERSION_1_3;
    ii.Instance           = ctx_.instance;
    ii.PhysicalDevice     = ctx_.phys;
    ii.Device             = ctx_.device;
    ii.QueueFamily        = ctx_.family;
    ii.Queue              = ctx_.queue;
    ii.DescriptorPoolSize = 64;
    ii.MinImageCount      = 2;
    ii.ImageCount         = uint32_t(swapImages_.size());
    ii.PipelineCache      = ctx_.pipelineCache;
    ii.UseDynamicRendering = true;
    ii.PipelineInfoMain.PipelineRenderingCreateInfo = {VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO_KHR};
    ii.PipelineInfoMain.PipelineRenderingCreateInfo.colorAttachmentCount = 1;
    ii.PipelineInfoMain.PipelineRenderingCreateInfo.pColorAttachmentFormats = &swapFormat_;
    ImGui_ImplVulkan_Init(&ii);
}

// ─── Simulation management ──────────────────────────────────────────────────

void App::rebuildSolver() {
    vkDeviceWaitIdle(ctx_.device);
    ++rebuildCount_;
    const GridConfig old = solver_.grid();
    const bool had = solver_.created();
    solver_.destroy();

    GridConfig g;
    if (realtime_) { g.nx = rtGrid_[0]; g.ny = rtGrid_[1]; g.nz = rtGrid_[2]; }
    else { g.nx = kGrids[gridIndex_].nx; g.ny = kGrids[gridIndex_].ny; g.nz = kGrids[gridIndex_].nz; }
    g.precision = precision_;
    updateFluid();
    g.gas = wantGas();
    try {
        solver_.create(ctx_, g);
    } catch (const std::exception& e) {
        status_ = std::string("Grid not created: ") + e.what();
        statusUntil_ = glfwGetTime() + 6;
        gridIndex_ = 0;
        realtime_ = false;
        g.nx = kGrids[0].nx; g.ny = kGrids[0].ny; g.nz = kGrids[0].nz;
        solver_.create(ctx_, g);
    }

    // Keep the body where it was relative to the tunnel, scaled with it; in
    // real time the planner has placed it in the fitted tunnel.
    if (realtime_) {
        rtRatio_ = 0.f;
        rtDebt_ = 0;
        rtCheckAt_ = glfwGetTime() + 4.0;       // let the step budget settle first
        rtCalibrateUntil_ = glfwGetTime() + 12.0;
        if (body_.length > 0) body_.span *= rtLength_ / body_.length;
        body_.length = rtLength_;
        body_.center = rtCenter_;
    } else if (restoreBody_) {
        // Back from the fitted real-time tunnel: the preset's own body size
        // and place, with the current shape and angles.
        restoreBody_ = false;
        body_.length = savedBody_.length;
        body_.span   = savedBody_.span;
        body_.center = savedBody_.center;
    } else if (had && old.ny > 0) {
        const glm::vec3 frac = body_.center / glm::vec3(float(old.nx), float(old.ny), float(old.nz));
        body_.center = frac * glm::vec3(float(g.nx), float(g.ny), float(g.nz));
        const float s = float(g.ny) / float(old.ny);
        body_.length *= s;
        body_.span *= s;
    } else {
        body_.center = {0.3f * float(g.nx), 0.5f * float(g.ny) + 0.25f, 0.5f * float(g.nz) + 0.25f};
        body_.length = 0.25f * float(std::min(g.ny, g.nz));
    }
    // Lattice speed 0.1 (lattice Mach 0.17) rather than the textbook 0.05-0.08:
    // each step covers 25% more physical time than at 0.08 for a little more
    // compressibility error. Measured in --validate stability, going all the
    // way to 0.15 moves C_D by 0.2-2%.
    solver_.flow.uIn = 0.1f;   // LES is decided in updateScaling()
    solver_.flow.ground = road_;
    placeOnRoad();
    for (auto& f : frames_) f.stepped = false;
    stepsSmooth_ = 1; stepsPerFrame_ = 1;   // re-measure on the new grid
    const bool asked = resetRequested_;
    applyGeometry();                        // may ask for the reset that follows anyway
    resetRequested_ = asked;
    resetFlow();
    if (!solver_.grid().gas && view_.field > Field::QCriterion) view_.field = Field::Speed;
    view_.slice = body_.center.z;
    fitPending_ = true;
}

// Real time needs one step per dt = u_lat dx / U of simulated time, i.e.
// U N / (u_lat L) steps per wall-clock second with N cells along the body of
// length L, and every step updates every cell. The tunnel is fitted around
// the body (one length upstream, three downstream, 1.5 body sizes of
// clearance across, which keeps blockage near 5%), so it holds vol * N^3
// cells. Real time is affordable while vol N^4 U / (u_lat L) stays within a
// share of the GPU's throughput, which fixes N.
void App::planRealtime(double throughput) {
    bool through = false;
    const glm::vec3 e = geometry_.extent(body_, through);        // body lengths
    const float my = std::max(1.5f * e.y, 0.35f), mz = std::max(1.5f * e.z, 0.35f);
    // On the road the body needs clearance above only.
    const glm::vec3 V(1.f + e.x + 3.f, e.y + (road_ ? 1.f : 2.f) * my, through ? 1.f : e.z + 2.f * mz);
    const double vol = double(V.x) * V.y * V.z;
    rtThroughput_ = throughput;
    const double uLat = 0.1, share = 0.75;      // leave a quarter of the GPU for rendering
    const double stepsPerCell = speed_ / (uLat * length_);       // per wall second, per cell along L
    double n = std::pow(share * throughput / (vol * stepsPerCell), 0.25);
    const double maxCells = 0.85 * double(ctx_.vramBytes) / bytesPerCell(precision_);
    n = std::clamp(n, 12.0, std::min(std::cbrt(maxCells / vol), 600.0));
    // Rows a multiple of the 32 x 8 workgroup so no lanes idle at the edges.
    rtGrid_[0] = std::max(32u, uint32_t(std::ceil(V.x * n / 32.0)) * 32u);
    rtGrid_[1] = std::max(8u, uint32_t(std::ceil(V.y * n / 8.0)) * 8u);
    rtGrid_[2] = std::max(8u, uint32_t(std::ceil(V.z * n)));
    rtLength_ = float(n);
    rtCenter_ = {float((1.0 + 0.5 * e.x) * n), road_ ? 0.5f + 0.5f * e.y * float(n) : 0.5f * float(rtGrid_[1]) + 0.25f,
                 0.5f * float(rtGrid_[2]) + 0.25f};
}

// The body's lowest point on the road's wall plane, y = 1/2.
void App::placeOnRoad() {
    if (!road_) return;
    bool through = false;
    body_.center.y = 0.5f + 0.5f * geometry_.extent(body_, through).y * body_.length;
}

void App::applyGeometry() {
    vkDeviceWaitIdle(ctx_.device);
    if (body_.shape == Shape::Mesh && !geometry_.hasMesh()) body_.shape = Shape::Sphere;
    // A wing or cylinder spanning the tunnel is a 2D section: undisturbed wind
    // imposed on the side faces would cut through it (C_D 0.037 instead of 0.025
    // for the wing at 10 deg), so those become periodic.
    solver_.flow.periodicZ = spansTunnel();
    // The finer grids stay put while the body turns or moves inside them. New
    // ones start empty, so the flow restarts with them.
    const int levels = realtime_ || solver_.grid().gas ? 0 : refineLevels_;
    if (!geometry_.refinementHolds(solver_, body_, levels)) {
        const bool had = solver_.levels() > 0;
        if (!geometry_.refine(solver_, body_, levels)) {
            status_ = "No room for " + std::to_string(levels) + " finer grid" + (levels > 1 ? "s" : "") + ": using "
                    + std::to_string(solver_.levels()) + ". Try a smaller body, a larger tunnel or FP16 storage.";
            statusUntil_ = glfwGetTime() + 6;
        }
        if (had || solver_.levels() > 0) resetRequested_ = true;
    }
    geometry_.apply(solver_, body_);
    updateScaling();
}

void App::resetFlow() {
    vkDeviceWaitIdle(ctx_.device);
    solver_.flow.circulation = 0.f;
    ++resetCount_;
    updateScaling();
    ctx_.submitNow([&](VkCommandBuffer cmd) { solver_.reset(cmd); });
    histResidual_.clear(); histCd_.clear(); histCl_.clear();
    for (auto& f : frames_) f.stepped = false;
}

void App::updateFluid() {
    props_ = properties(ambient_);
    reRequested_ = float(speed_ * length_ / props_.nu);
    mach_ = float(speed_ / props_.sound);
}

// Lattice Boltzmann holds up to about Mach 0.3, where the density starts to
// change by more than 5 %. Water stays incompressible at any speed offered, and
// real time cannot afford the short time steps.
bool App::wantGas() const {
    return !realtime_ && props_.gamma > 0 && (regime_ == 2 || (regime_ == 0 && mach_ > 0.3f));
}

void App::updateScaling() {
    updateFluid();
    const float cells = std::max(body_.length, 1.f);
    if (wantGas() != solver_.grid().gas) rebuildRequested_ = true;
    if (solver_.grid().gas) {
        auto& f = solver_.flow;
        const GasScaling s = scaleGas(mach_, reRequested_, cells);
        const bool air = ambient_.kind == FluidKind::Air;
        f.uIn = s.uIn; f.nu = s.nu; f.mach = mach_;
        f.gamma = float(props_.gamma);
        f.sutherland = float((air ? 110.4 : 222.0) / ambient_.T);       // as in fluid.cpp
        f.prandtl = air ? 0.71f : 0.76f;
        f.wallModel = false;
        reSimulated_ = reRequested_;
        reResolved_ = 0.f; tauClamped_ = false;
        dx_ = length_ / cells;
        dt_ = f.uIn * dx_ / speed_;
        return;
    }
    const float u = solver_.flow.uIn;
    const FlowScaling s = scaleFlow(reRequested_, cells, u, flowModel_, solver_.levels());
    solver_.flow.tau = s.tau;
    solver_.flow.smagorinsky = s.smagorinsky;
    solver_.flow.mixLength = s.mixLength;
    reSimulated_ = s.reSimulated;
    reResolved_ = s.reResolved;
    tauClamped_ = s.limited;
    const bool wm = wallModel_ && s.smagorinsky > 0 && s.reSimulated > 2e4f;
    if (wm != solver_.flow.wallModel) {
        solver_.flow.wallModel = wm;
        geometryDirty_ = true;      // it decides which cells are solid (classify.comp)
    }
    dx_ = length_ / cells;
    dt_ = speed_ > 0 ? u * dx_ / speed_ : 0.f;
}

// Force coefficients use the convention of the body type: planform area
// (chord x span) for a wing, projected frontal area for everything else.
// Normalising a pitched wing by its frontal area would inflate C_L severalfold.
double App::referenceArea() const {
    if (body_.shape == Shape::Wing)
        return double(body_.length) * (body_.span > 0 ? body_.span : double(solver_.grid().nz));
    return std::max(geometry_.frontalCells(), 1.0);
}

bool App::spansTunnel() const {
    return body_.span <= 0 && (body_.shape == Shape::Cylinder || body_.shape == Shape::Wing)
        && body_.yaw == 0.f && body_.roll == 0.f;
}

glm::vec3 App::bodyBoundsHalf() const {
    const auto& g = solver_.grid();
    const float r = 0.5f * body_.length;
    const bool through = body_.span <= 0 && (body_.shape == Shape::Cylinder || body_.shape == Shape::Wing);
    if (through) return glm::vec3(float(std::max({g.nx, g.ny, g.nz})));
    const float ext = std::max(r, 0.5f * body_.span);
    return glm::vec3(ext * 1.75f + 10.f);    // covers any rotation, plus the SDF band
}

void App::fitView() {
    const auto& g = solver_.grid();
    const glm::vec3 n(float(g.nx), float(g.ny), float(g.nz));
    glm::vec2 plane = view_.axis == 2 ? glm::vec2(n.x, n.y) : view_.axis == 1 ? glm::vec2(n.x, n.z)
                                                                              : glm::vec2(n.z, n.y);
    view_.center = 0.5f * (plane - 1.f);
    const glm::vec2 fit = plane / glm::vec2(std::max(viewportW_, 1.f), std::max(viewportH_, 1.f));   // cells per pixel
    view_.cellsPerPixel = 1.04f * std::max(fit.x, fit.y);
    // A tunnel much flatter (or narrower) than the viewport, like the one
    // real time fits around a car, would be a thin strip with most of the
    // screen empty. Zoom in towards filling the short way, but keep 1.8 body
    // lengths in view along the tunnel, the body a third of the way in with
    // its wake behind it; panning shows the rest.
    if (std::min(fit.x, fit.y) < 0.5f * std::max(fit.x, fit.y)) {
        const int along = fit.x > fit.y ? 0 : 1;
        const float longPx = along == 0 ? viewportW_ : viewportH_;
        view_.cellsPerPixel = std::max(1.04f * std::min(fit.x, fit.y), 1.8f * body_.length / std::max(longPx, 1.f));
        view_.cellsPerPixel = std::min(view_.cellsPerPixel, 1.04f * std::max(fit.x, fit.y));
        const glm::vec3 c = body_.center;
        const glm::vec2 body = view_.axis == 2 ? glm::vec2(c.x, c.y) : view_.axis == 1 ? glm::vec2(c.x, c.z)
                                                                                      : glm::vec2(c.z, c.y);
        const float visible = view_.cellsPerPixel * (along == 0 ? viewportW_ : viewportH_);
        const bool downstream = view_.axis != 0 && along == 0;     // the long way is the flow direction
        view_.center[along] = std::clamp(body[along] + (downstream ? visible / 6.f : 0.f), 0.5f * visible,
                                         plane[along] - 0.5f * visible);
    }
    view_.target = 0.5f * (n - 1.f);
    view_.distance = 1.4f * std::max({n.x, n.y, n.z});
    view_.yaw = -55.f; view_.pitch = 28.f;
}

// ─── Frame loop ─────────────────────────────────────────────────────────────

void App::collectResults(Frame& f, uint32_t slot) {
    if (!f.stepped) return;
    f.stepped = false;
    simMs_ = solver_.lastBatchMs(slot);
    if (simMs_ > 0) mlups_ = double(solver_.updatesPerStep()) * f.steps / (simMs_ * 1e3);
    force_ = solver_.forces(slot);
    // Far-field faces of a lifting section: see inletVelocity in step.comp.
    auto& fl = solver_.flow;
    const bool lifting = body_.shape == Shape::Wing && spansTunnel() && !road_ && std::isfinite(force_[1]);
    fl.vortexX = body_.center.x; fl.vortexY = body_.center.y;
    fl.circulation = lifting ? followCirculation(fl.circulation, force_[1], fl.uIn, float(solver_.grid().nz), f.steps) : 0.f;
    stats_ = solver_.stats(slot);
    const double area = referenceArea();
    const double q = 0.5 * solver_.flow.uIn * solver_.flow.uIn;
    push(histCd_, float(force_[0] / (q * area)));
    push(histCl_, float(force_[1] / (q * area)));
    push(histResidual_, float(std::log10(std::max(stats_.residual, 1e-12f))));
    // Safety net: the collision caps |u| at 0.4, so a peak there (or a NaN)
    // means the run diverged. Restart rather than show a dead field. A gas
    // cannot go faster than with all its heat turned into speed.
    const float limit = solver_.grid().gas ? 1.5f * fl.uIn * std::sqrt(1.f + 2.f / ((fl.gamma - 1.f) * fl.mach * fl.mach)) : 0.39f;
    if (!std::isfinite(stats_.maxU) || stats_.maxU > limit) {
        // Report where (rare, so the full readback is affordable).
        std::vector<float> rhoU;
        solver_.finest().probe(rhoU);
        const auto& g = solver_.finest().grid();
        size_t worst = 0; double wu = -1;
        for (size_t c = 0; c < solver_.finest().cells(); ++c) {
            const double v = std::hypot(rhoU[4 * c + 1], rhoU[4 * c + 2], rhoU[4 * c + 3]);
            if (!std::isfinite(v)) { worst = c; break; }
            if (v > wu) { wu = v; worst = c; }
        }
        std::fprintf(stderr, "flow diverged: |u| %.3f, rho %.3f at (%zu, %zu, %zu) of %u x %u x %u, body at (%.0f, %.0f, %.0f) of the outer grid\n",
                     wu, rhoU[4 * worst], worst % g.nx, worst / g.nx % g.ny, worst / (size_t(g.nx) * g.ny),
                     g.nx, g.ny, g.nz, body_.center.x, body_.center.y, body_.center.z);
        resetRequested_ = true;
        status_ = solver_.grid().gas ? "The flow diverged and was restarted."
                                     : "The flow diverged and was restarted. Lower the lattice speed if it repeats.";
        statusUntil_ = glfwGetTime() + 8;
    }
    // Fill a GPU-time budget per frame with steps, whatever the grid size.
    // Every frame also writes the render field, sums forces, gathers stats
    // and renders: worth up to a quarter of a step, so at one step per frame
    // the big grids lost 15-24% to it. Hence 14 ms while the user is
    // interacting (smooth panning), 40 ms when just watching. The smoothed
    // count is kept fractional: rounding it each frame stalled the
    // controller at 1-6 steps, well short of its budget.
    if (simMs_ > 0) {
        const double budget = glfwGetTime() - lastInput_ < 1.0 ? 14.0 : 40.0;
        const double want = f.steps * budget / simMs_;
        stepsSmooth_ = std::clamp(0.7 * stepsSmooth_ + 0.3 * want, 1.0, 4000.0);
        stepsPerFrame_ = uint32_t(std::lround(stepsSmooth_));
    }
}

void App::frame() {
    glfwPollEvents();
    int fw = 0, fh = 0;
    glfwGetFramebufferSize(window_, &fw, &fh);
    if (fw == 0 || fh == 0) { glfwWaitEvents(); return; }
    if (swapDirty_) {
        vkDeviceWaitIdle(ctx_.device);
        initSwapchain();
        ImGui_ImplVulkan_SetMinImageCount(2);
        swapDirty_ = false;
    }

    const uint32_t slot = uint32_t(frameCount_ % Solver::kSlots);
    Frame& f = frames_[slot];
    vkWaitForFences(ctx_.device, 1, &f.fence, VK_TRUE, UINT64_MAX);
    collectResults(f, slot);
    renderer_.resize(slot, uint32_t(viewportW_), uint32_t(viewportH_));

    ImGui_ImplVulkan_NewFrame();
    ImGui_ImplGlfw_NewFrame();
    if (uiTest_) uiTest_->input(*this);
    ImGui::NewFrame();
    drawUi();
    handleKeys();
    ImGui::Render();
    const ImGuiIO& io = ImGui::GetIO();
    if (ImGui::IsAnyItemActive() || io.MouseWheel != 0 || io.MouseDown[0] || io.MouseDown[1] || io.MouseDown[2])
        lastInput_ = glfwGetTime();

    if (rebuildRequested_) { rebuildRequested_ = false; geometryDirty_ = false; rebuildSolver(); }
    if (geometryDirty_)    { geometryDirty_ = false; applyGeometry(); }
    if (resetRequested_)   { resetRequested_ = false; resetFlow(); }

    uint32_t image = 0;
    const VkResult acq = vkAcquireNextImageKHR(ctx_.device, swapchain_, UINT64_MAX, f.acquired,
                                               VK_NULL_HANDLE, &image);
    if (acq == VK_ERROR_OUT_OF_DATE_KHR) { swapDirty_ = true; return; }
    vkResetFences(ctx_.device, 1, &f.fence);

    VkCommandBuffer cmd = f.cmd;
    vkResetCommandBuffer(cmd, 0);
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(cmd, &bi);
    gpu::Context::computeBarrier(cmd);
    // Steps this frame. Normally as many as fit the GPU budget. In real time,
    // exactly as many as the wall clock has moved on (up to the budget); if
    // the GPU falls behind, the debt is dropped rather than allowed to grow.
    uint32_t steps = stepsPerFrame_;
    const double now = glfwGetTime();
    if (realtime_ && running_) {
        const double wall = std::min(now - rtLastWall_, 0.1);
        rtDebt_ += wall;
        steps = dt_ > 0 ? uint32_t(std::min(rtDebt_ / double(dt_), double(stepsPerFrame_))) : 0u;
        rtDebt_ = std::min(rtDebt_ - steps * double(dt_), 0.05);
        if (wall > 0) rtRatio_ = 0.9f * rtRatio_ + 0.1f * float(steps * double(dt_) / wall);
        // Falling behind while a new tunnel calibrates: the throughput the
        // plan assumed was optimistic, so refit with fewer cells (the needed
        // throughput scales as N^4: N shrinks by the fourth root). Only then:
        // a refit rebuilds the tunnel, rescaling the model and restarting the
        // flow, and later slowdowns are usually passing (3D view, dragging,
        // another program on the GPU). Those show as a ratio below 1 instead.
        const bool interacting = now - lastInput_ < 1.0;
        if (now > rtCheckAt_ && now < rtCalibrateUntil_ && !interacting) {
            rtCheckAt_ = now + 3.0;
            if (rtRatio_ < 0.85f && rtRatio_ > 0.f) {
                planRealtime(rtThroughput_ * rtRatio_ * 0.885);   // N shrinks by (ratio)^(1/4) x 0.97
                rebuildRequested_ = true;
                status_ = "Real time: GPU falling behind, refitting with fewer cells";
                statusUntil_ = now + 4;
            }
        }
    }
    rtLastWall_ = now;
    if (running_ && steps > 0) {
        solver_.recordSteps(cmd, steps, true, true, slot, true);
        solver_.recordStats(cmd, slot);
        f.stepped = true;
        f.steps = steps;
    }
    const glm::vec3 half = bodyBoundsHalf();
    renderer_.record(cmd, slot, solver_, view_, body_.center - half, body_.center + half);

    VkImageMemoryBarrier2 ib{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
    ib.srcStageMask  = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
    ib.dstStageMask  = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
    ib.dstAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
    ib.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    ib.newLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    ib.image = swapImages_[image];
    ib.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    VkDependencyInfo di{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    di.imageMemoryBarrierCount = 1;
    di.pImageMemoryBarriers = &ib;
    vkCmdPipelineBarrier2(cmd, &di);

    VkRenderingAttachmentInfo ca{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
    ca.imageView   = swapViews_[image];
    ca.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    ca.loadOp      = VK_ATTACHMENT_LOAD_OP_CLEAR;
    ca.storeOp     = VK_ATTACHMENT_STORE_OP_STORE;
    ca.clearValue.color = {{0.05f, 0.05f, 0.06f, 1.f}};
    VkRenderingInfo ri{VK_STRUCTURE_TYPE_RENDERING_INFO};
    ri.renderArea = {{0, 0}, swapExtent_};
    ri.layerCount = 1;
    ri.colorAttachmentCount = 1;
    ri.pColorAttachments = &ca;
    vkCmdBeginRendering(cmd, &ri);
    ImGui_ImplVulkan_RenderDrawData(ImGui::GetDrawData(), cmd);
    vkCmdEndRendering(cmd);

    std::string shot = !capturePath_.empty() && frameCount_ == captureFrames_ ? capturePath_ : std::string();
    if (uiTest_ && !uiTest_->shotPath.empty()) { shot = uiTest_->shotPath; uiTest_->shotPath.clear(); }
    const bool capture = !shot.empty();
    if (!capturePath_.empty() && frameCount_ == captureFrames_ / 2) {
        captureSteps0_ = solver_.t;
        captureWall0_ = glfwGetTime();
    }
    ib.srcStageMask  = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
    ib.srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
    ib.oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    if (capture) {
        // Copy the finished window image out before presenting it.
        const VkDeviceSize bytes = VkDeviceSize(swapExtent_.width) * swapExtent_.height * 4;
        if (captureBuf_.size < bytes) {
            ctx_.destroyBuffer(captureBuf_);
            captureBuf_ = ctx_.createBuffer(bytes, 0, gpu::Mem::Readback);
        }
        ib.dstStageMask  = VK_PIPELINE_STAGE_2_COPY_BIT;
        ib.dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT;
        ib.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        vkCmdPipelineBarrier2(cmd, &di);
        VkBufferImageCopy c{};
        c.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        c.imageExtent = {swapExtent_.width, swapExtent_.height, 1};
        vkCmdCopyImageToBuffer(cmd, swapImages_[image], VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, captureBuf_.buf, 1, &c);
        ib.srcStageMask  = VK_PIPELINE_STAGE_2_COPY_BIT;
        ib.srcAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT;
        ib.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    }
    ib.dstStageMask  = VK_PIPELINE_STAGE_2_NONE;
    ib.dstAccessMask = 0;
    ib.newLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
    vkCmdPipelineBarrier2(cmd, &di);
    vkEndCommandBuffer(cmd);

    const VkPipelineStageFlags waitStage = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.waitSemaphoreCount   = 1;
    si.pWaitSemaphores      = &f.acquired;
    si.pWaitDstStageMask    = &waitStage;
    si.commandBufferCount   = 1;
    si.pCommandBuffers      = &cmd;
    si.signalSemaphoreCount = 1;
    si.pSignalSemaphores    = &renderDone_[image];
    gpu::check(vkQueueSubmit(ctx_.queue, 1, &si, f.fence), "frame submit");

    VkPresentInfoKHR pi{VK_STRUCTURE_TYPE_PRESENT_INFO_KHR};
    pi.waitSemaphoreCount = 1;
    pi.pWaitSemaphores    = &renderDone_[image];
    pi.swapchainCount     = 1;
    pi.pSwapchains        = &swapchain_;
    pi.pImageIndices      = &image;
    const VkResult pr = vkQueuePresentKHR(ctx_.queue, &pi);
    if (pr == VK_ERROR_OUT_OF_DATE_KHR || pr == VK_SUBOPTIMAL_KHR) swapDirty_ = true;
    if (capture) {
        vkDeviceWaitIdle(ctx_.device);
        saveCapture(shot, swapExtent_.width, swapExtent_.height);
        if (shot == capturePath_) glfwSetWindowShouldClose(window_, GLFW_TRUE);
    }
    if (uiTest_) uiTest_->afterFrame(*this);
    ++frameCount_;
}

// ─── UI ─────────────────────────────────────────────────────────────────────

void App::drawUi() {
    const ImGuiIO& io = ImGui::GetIO();
    const float left = 340.f * ImGui::GetStyle().FramePadding.x / 6.f;
    const float right = 320.f * ImGui::GetStyle().FramePadding.x / 6.f;
    const float w = io.DisplaySize.x, h = io.DisplaySize.y;
    drawControls(left, h);
    drawViewport(left, std::max(w - left - right, 50.f), h);
    drawStats(w - right, right, h);
}

void App::drawControls(float width, float height) {
    ImGui::SetNextWindowPos({0, 0});
    ImGui::SetNextWindowSize({width, height});
    ImGui::Begin("Controls", nullptr, ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoMove);
    ImGui::PushItemWidth(-110.f * ImGui::GetStyle().FramePadding.x / 6.f);

    ImGui::TextDisabled("WIND TUNNEL v3");
    if (ImGui::Button(running_ ? "Pause (Space)" : "Run (Space)", {ImGui::GetContentRegionAvail().x * 0.5f - 4, 0}))
        running_ = !running_;
    tag("Pause");
    ImGui::SameLine();
    if (ImGui::Button("Reset flow (R)", {-1, 0})) resetRequested_ = true;
    tag("Reset flow");
    const bool rtToggled = ImGui::Checkbox("Real time", &realtime_);
    tag("Real time");
    if (rtToggled) {
        if (realtime_) {
            savedGridIndex_ = gridIndex_;
            savedBody_ = body_;
            planRealtime(mlups_ > 0 && !solver_.grid().gas ? mlups_ * 1e6 : 8e9);
        } else {
            gridIndex_ = savedGridIndex_;
            restoreBody_ = true;
        }
        rebuildRequested_ = true;
    }
    if (ImGui::IsItemHovered())
        ImGui::SetTooltip("Air crosses the model at its actual speed: simulated time runs with the clock.\n"
                          "The tunnel is fitted around the body and the resolution set so the GPU keeps\n"
                          "up; expect fewer cells than in the presets. Size (cells) is set by the fit.");

    const bool bodyOpen = ImGui::CollapsingHeader("Body", ImGuiTreeNodeFlags_DefaultOpen);
    tag("Body");
    if (bodyOpen) {
        const char* shapes[] = {"Sphere", "Cube", "Cylinder", "NACA 0012 wing", "Imported model"};
        int s = int(body_.shape);
        const bool shapeChanged = ImGui::Combo("Shape", &s, shapes, 5);
        tag("Shape");
        if (shapeChanged) {
            if (Shape(s) == Shape::Mesh && !geometry_.hasMesh()) {
#ifdef _WIN32
                const std::string p = openModelDialog(window_);
                if (!p.empty()) loadMeshFile(p);
#else
                status_ = "Drop a model file onto the window to load it";
                statusUntil_ = glfwGetTime() + 5;
#endif
            } else {
                body_.shape = Shape(s);
                // Without it a wing stalls at angles where a real one does not;
                // it is not validated on other bodies.
                wallModel_ = body_.shape == Shape::Wing;
                placeOnRoad();
                geometryDirty_ = true;
                if (realtime_) { planRealtime(rtThroughput_); rebuildRequested_ = true; }
                // A different body is a new experiment. Keeping the old flow
                // would revive the vacated cells at rest, and that slug of
                // still air drifts downstream looking like a second obstacle.
                resetRequested_ = true;
            }
        }
#ifdef _WIN32
        if (ImGui::Button("Load model file...", {-1, 0})) {
            const std::string p = openModelDialog(window_);
            if (!p.empty()) loadMeshFile(p);
        }
#endif
        if (body_.shape == Shape::Mesh) {
            ImGui::TextDisabled("%s", meshName_.c_str());
            ImGui::PushTextWrapPos(0);
            ImGui::TextDisabled("%s", meshNote_.c_str());
            ImGui::PopTextWrapPos();
        }
        else ImGui::TextDisabled("Or drop an STL/OBJ/glTF/FBX/PLY file on the window");

        const auto& g = solver_.grid();
        const float maxLen = 0.9f * float(std::max({g.nx, g.ny, g.nz}));
        bool ch = false;
        // In real time the size in cells is the resolution the GPU can keep
        // up with, planned with the tunnel; a hand-set size was overwritten
        // at the next refit, rescaling the model. Body length (m) scales it.
        ImGui::BeginDisabled(realtime_);
        ch |= ImGui::SliderFloat("Size (cells)", &body_.length, 4.f, maxLen, "%.0f");
        tag("Size (cells)");
        ImGui::EndDisabled();
        if (realtime_ && ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled))
            ImGui::SetTooltip("Set by real time: the finest resolution the GPU keeps up with.\n"
                              "Body length (m) changes the model's real size.");
        if (body_.shape == Shape::Cylinder || body_.shape == Shape::Wing) {
            ch |= ImGui::SliderFloat("Span (cells)", &body_.span, 0.f, float(g.nz), body_.span <= 0 ? "full" : "%.0f");
            tag("Span (cells)");
        }
        ch |= ImGui::SliderFloat("Pitch", &body_.pitch, -90.f, 90.f, "%.1f deg");
        tag("Pitch");
        ch |= ImGui::SliderFloat("Yaw", &body_.yaw, -180.f, 180.f, "%.1f deg");
        tag("Yaw");
        ch |= ImGui::SliderFloat("Roll", &body_.roll, -180.f, 180.f, "%.1f deg");
        tag("Roll");
        ch |= ImGui::SliderFloat("Position x", &body_.center.x, 0.f, float(g.nx), "%.0f");
        tag("Position x");
        ImGui::BeginDisabled(road_);
        ch |= ImGui::SliderFloat("Position y", &body_.center.y, 0.f, float(g.ny), "%.0f");
        tag("Position y");
        ImGui::EndDisabled();
        ch |= ImGui::SliderFloat("Position z", &body_.center.z, 0.f, float(g.nz), "%.0f");
        tag("Position z");
        if (ImGui::Button("Zero angles", {-1, 0})) { body_.pitch = body_.yaw = body_.roll = 0; ch = true; }
        tag("Zero angles");
        if (ImGui::Checkbox("Road (moving ground)", &road_)) {
            solver_.flow.ground = road_;
            if (realtime_) { planRealtime(rtThroughput_); rebuildRequested_ = true; }
            ch = true;
            resetRequested_ = true;
        }
        tag("Road");
        if (ImGui::IsItemHovered())
            ImGui::SetTooltip("The tunnel floor becomes a road moving at the wind speed, as under a real car,\n"
                              "and the body stands on it. Needed for ground effect: a car's floor and\n"
                              "diffuser make most of its downforce against the road.");
        if (ch) placeOnRoad();      // size and angles change the lowest point
        // The geometry is re-voxelized on the GPU while the flow keeps
        // running, so rotating the body visibly reorganises the wake.
        geometryDirty_ |= ch;
    }

    const bool flowOpen = ImGui::CollapsingHeader("Flow", ImGuiTreeNodeFlags_DefaultOpen);
    tag("Flow");
    if (flowOpen) {
        bool ch = false;
        int kind = int(ambient_.kind);
        const char* kinds[] = {"Air", "Water", "Carbon dioxide"};
        const bool fluidChanged = ImGui::Combo("Fluid", &kind, kinds, 3);
        tag("Fluid");
        if (fluidChanged) {
            ambient_ = {FluidKind(kind), 293.15, 101325.0};
            ch = true;
        }
        // Ambient state. Temperature and pressure set the fluid's density,
        // viscosity and speed of sound, hence Re, Mach and every
        // dimensional result.
        float tC = float(ambient_.T - 273.15);
        const bool liquid = ambient_.kind == FluidKind::Water;
        if (ImGui::SliderFloat("Temperature", &tC, liquid ? 0.5f : -90.f, liquid ? 99.5f : 400.f, "%.1f C")) {
            ambient_.T = double(tC) + 273.15;
            ch = true;
        }
        tag("Temperature");
        float pKpa = float(ambient_.p / 1000.0);
        if (ImGui::SliderFloat("Pressure", &pKpa, 0.1f, 10000.f, "%.2f kPa", ImGuiSliderFlags_Logarithmic)) {
            ambient_.p = double(pKpa) * 1000.0;
            ch = true;
        }
        tag("Pressure");
        if (ambient_.kind == FluidKind::Air) {
            if (ImGui::SliderFloat("ISA altitude", &altitude_, 0.f, 20000.f, "%.0f m")) {
                standardAtmosphere(altitude_, ambient_.T, ambient_.p);
                ch = true;
            }
            tag("ISA altitude");
        }
        if (ImGui::IsItemHovered())
            ImGui::SetTooltip("International Standard Atmosphere: sets temperature and pressure\n"
                              "for the altitude.");
        if (ImGui::Button("Sea level", {ImGui::GetContentRegionAvail().x / 3 - 4, 0})) {
            ambient_ = {FluidKind::Air, 288.15, 101325.0}; altitude_ = 0; ch = true;
        }
        tag("Sea level");
        ImGui::SameLine();
        if (ImGui::Button("Mars", {ImGui::GetContentRegionAvail().x / 2 - 4, 0})) {
            ambient_ = {FluidKind::CO2, 210.0, 610.0}; ch = true;   // mean surface conditions
        }
        tag("Mars");
        ImGui::SameLine();
        if (ImGui::Button("Water", {-1, 0})) { ambient_ = {FluidKind::Water, 293.15, 101325.0}; ch = true; }
        tag("Water");
        ImGui::TextDisabled("rho %.4g kg/m3   mu %.3g Pa s\nnu %.3g m2/s   c %.0f m/s",
                            props_.rho, props_.mu, props_.nu, props_.sound);
        // In real time the step rate depends on speed and length, so the
        // tunnel is refitted when either settles (on release, not mid-drag).
        bool refit = false;
        ch |= ImGui::SliderFloat("Wind speed", &speed_, 0.5f, 1700.f, "%.1f m/s", ImGuiSliderFlags_Logarithmic);
        refit |= ImGui::IsItemDeactivatedAfterEdit();
        tag("Wind speed");
        ch |= ImGui::SliderFloat("Body length", &length_, 0.005f, 50.f, "%.3f m", ImGuiSliderFlags_Logarithmic);
        refit |= ImGui::IsItemDeactivatedAfterEdit();
        tag("Body length");
        const char* regimes[] = {"Auto", "Low speed", "Compressible"};
        ImGui::BeginDisabled(realtime_ || liquid);
        if (ImGui::Combo("Solver", &regime_, regimes, 3)) updateScaling();
        tag("Solver");
        ImGui::EndDisabled();
        if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled))
            ImGui::SetTooltip("Low speed: lattice Boltzmann, which solves the Navier-Stokes equations for a\n"
                              "gas at constant temperature. Fast, and right up to about Mach 0.3.\n"
                              "Compressible: the full Navier-Stokes equations with the energy equation, for\n"
                              "transonic and supersonic flow: shocks, heating, changing density. About six\n"
                              "times slower, no finer grids, no real time.\n"
                              "Auto: compressible above Mach 0.3.");
        const bool gas = solver_.grid().gas;
        ImGui::TextDisabled("Now: %s, Mach %.2f", gas ? "compressible" : "low speed", mach_);
        ImGui::BeginDisabled(realtime_ || gas);
        ch |= ImGui::SliderFloat("Lattice speed", &solver_.flow.uIn, 0.02f, 0.15f, "%.3f");
        tag("Lattice speed");
        ImGui::EndDisabled();
        if (ImGui::IsItemHovered())
            ImGui::SetTooltip("Inlet speed in lattice units. Higher develops the flow faster per step;\n"
                              "above ~0.1 compressibility error grows (lattice Mach = %.2f).",
                              solver_.flow.uIn * std::sqrt(3.f));
        if (ch) updateScaling();
        if (realtime_ && refit) {
            // Rebuild only for a real change of resolution: a rebuild restarts the flow.
            const float before = rtLength_;
            uint32_t grid[3] = {rtGrid_[0], rtGrid_[1], rtGrid_[2]};
            const glm::vec3 center = rtCenter_;
            planRealtime(rtThroughput_);
            if (std::abs(rtLength_ / before - 1.f) > 0.15f) rebuildRequested_ = true;
            else { rtLength_ = before; rtCenter_ = center; std::copy(grid, grid + 3, rtGrid_); }
        }
        ImGui::BeginDisabled(gas);      // the compressible solver has its own walls and needs no model
        const char* models[] = {"Auto", "Laminar (resolved)", "Turbulent (LES)"};
        if (ImGui::Combo("Flow model", &flowModel_, models, 3)) updateScaling();
        tag("Flow model");
        if (ImGui::IsItemHovered())
            ImGui::SetTooltip("Laminar: the Navier-Stokes equations are solved directly, no turbulence model,\n"
                              "up to Re %.0f, the most this grid resolves; above it the run would diverge,\n"
                              "so Laminar simulates that Re instead.\n"
                              "Turbulent: Smagorinsky LES for eddies smaller than a cell.\n"
                              "Auto: LES only above Re %.0f, where this body's resolution stops\n"
                              "resolving the smallest eddies.", reResolved_, reResolved_);
        if (!gas) ImGui::TextDisabled("Now: %s", solver_.flow.smagorinsky > 0 ? "turbulent, LES on" : "laminar, resolved");
        ImGui::Checkbox("Interpolated walls", &solver_.flow.bouzidi);
        tag("Interpolated walls");
        if (ImGui::IsItemHovered())
            ImGui::SetTooltip("Bouzidi bounce-back: the wall sits at its true sub-cell position\n"
                              "instead of on the voxel staircase.");
        if (ImGui::Checkbox("Wall model", &wallModel_)) updateScaling();
        tag("Wall model");
        if (ImGui::IsItemHovered())
            ImGui::SetTooltip("Law-of-the-wall slip at the body for high Reynolds numbers, where the\n"
                              "first cell is far outside the viscous sublayer. Cuts the drag of attached\n"
                              "flow several-fold. Acts only above Re 20 000 with LES. On by default for\n"
                              "the wing; validated on an airfoil in 2D only.");
        ImGui::SliderFloat("Inlet turbulence", &solver_.flow.turbulence, 0.f, 0.1f, "%.3f");
        tag("Inlet turbulence");
        ImGui::EndDisabled();
    }

    const bool gridOpen = ImGui::CollapsingHeader("Grid", ImGuiTreeNodeFlags_DefaultOpen);
    tag("Grid");
    if (gridOpen) {
        const double cellBytes = solver_.grid().gas ? Solver::bytesPerCell(solver_.grid()) : bytesPerCell(precision_);
        auto label = [&](int i) {
            const auto& p = kGrids[i];
            const double cells = double(p.nx) * p.ny * p.nz;
            static char buf[96];
            std::snprintf(buf, sizeof buf, "%s  (%.0fM, %.1f GiB)", p.name, cells / 1e6,
                          cells * cellBytes / double(1ull << 30));
            return buf;
        };
        if (realtime_)
            ImGui::TextDisabled("Fitted for real time: %u x %u x %u (%.1fM)", rtGrid_[0], rtGrid_[1], rtGrid_[2],
                                double(rtGrid_[0]) * rtGrid_[1] * rtGrid_[2] / 1e6);
        else if (ImGui::BeginCombo("Cells", label(gridIndex_))) {
            tag("Cells");
            for (int i = 0; i < int(std::size(kGrids)); ++i) {
                const double need = double(kGrids[i].nx) * kGrids[i].ny * kGrids[i].nz * cellBytes;
                const bool fits = need < 0.92 * double(ctx_.vramBytes);
                if (ImGui::Selectable(label(i), i == gridIndex_, fits ? 0 : ImGuiSelectableFlags_Disabled)) {
                    gridIndex_ = i;
                    rebuildRequested_ = true;
                }
            }
            ImGui::EndCombo();
        } else tag("Cells");
        const char* finer[] = {"Off", "2x finer round the body", "4x finer round the body"};
        ImGui::BeginDisabled(realtime_ || solver_.grid().gas);
        if (ImGui::Combo("Refinement", &refineLevels_, finer, Renderer::kLevels)) geometryDirty_ = true;
        tag("Refinement");
        ImGui::EndDisabled();
        if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled))
            ImGui::SetTooltip("Nested boxes of smaller cells round the body: the detail of a much larger grid\n"
                              "where it matters. Size (cells) stays in cells of the outer grid. Under a car\n"
                              "it keeps gaps open that the outer grid would close. Low-speed solver only.");
        ImGui::BeginDisabled(solver_.grid().gas);
        const char* precs[] = {"FP32", "FP16S", "FP16C"};
        int p = int(precision_);
        if (ImGui::Combo("Storage", &p, precs, 3)) { precision_ = Precision(p); rebuildRequested_ = true; }
        tag("Storage");
        ImGui::EndDisabled();
        if (ImGui::IsItemHovered())
            ImGui::SetTooltip("Memory format of the distribution functions; arithmetic is always FP32.\n"
                              "FP16C halves memory and roughly doubles speed. Against FP32 it moves bluff-body\n"
                              "drag and shedding frequency by under 1%%, but thin laminar boundary layers at\n"
                              "low viscosity come out 2-6%% thinner: use FP32 for skin friction.");
    }

    const bool viewOpen = ImGui::CollapsingHeader("View", ImGuiTreeNodeFlags_DefaultOpen);
    tag("View");
    if (viewOpen) {
        ImGui::RadioButton("2D slice", &view_.mode3d, 0); tag("2D slice"); ImGui::SameLine();
        ImGui::RadioButton("3D (V)", &view_.mode3d, 1); tag("3D (V)");
        const char* fields[] = {"Velocity", "Pressure", "Vorticity", "Q-criterion", "Mach number", "Temperature",
                                "Density gradient"};
        const int nFields = solver_.grid().gas ? 7 : 4;
        int fi = int(view_.field);
        if (ImGui::Combo("Field (1-7)", &fi, fields, nFields)) view_.field = Field(fi);
        tag("Field");
        const int oldAxis = view_.axis;
        ImGui::Text("Slice normal"); ImGui::SameLine();
        ImGui::RadioButton("X", &view_.axis, 0); tag("X"); ImGui::SameLine();
        ImGui::RadioButton("Y", &view_.axis, 1); tag("Y"); ImGui::SameLine();
        ImGui::RadioButton("Z", &view_.axis, 2); tag("Z");
        const auto& g = solver_.grid();
        const float axisLen = float(view_.axis == 0 ? g.nx : view_.axis == 1 ? g.ny : g.nz);
        if (view_.axis != oldAxis) {
            view_.slice = view_.axis == 0 ? body_.center.x : view_.axis == 1 ? body_.center.y : body_.center.z;
            fitView();
        }
        ImGui::SliderFloat("Slice ([ ])", &view_.slice, 0.f, axisLen - 1.f, "%.1f");
        tag("Slice");
        ImGui::Checkbox("Auto colour range", &autoRange_);
        tag("Auto colour range");
        if (autoRange_) {
            ImGui::SliderFloat("Range scale", &rangeScale_, 0.05f, 20.f, "%.2fx", ImGuiSliderFlags_Logarithmic);
            tag("Range scale");
        } else {
            ImGui::DragFloat("Low", &view_.lo, 1e-4f, 0, 0, "%.5f"); tag("Low");
            ImGui::DragFloat("High", &view_.hi, 1e-4f, 0, 0, "%.5f"); tag("High");
        }
        ImGui::Checkbox("Show lattice when zoomed", &view_.grid);
        tag("Show lattice when zoomed");
        if (view_.field == Field::Pressure) {
            ImGui::Checkbox("Absolute pressure", &absolutePressure_);
            tag("Absolute pressure");
        }
        if (ImGui::Button("Fit view (H)", {ImGui::GetContentRegionAvail().x * 0.5f - 4, 0})) fitView();
        tag("Fit view");
        ImGui::SameLine();
        if (ImGui::Button("Snapshot (S)", {-1, 0})) snapshot();
        tag("Snapshot");
    }
    ImGui::PopItemWidth();

    ImGui::Separator();
    ImGui::TextDisabled("Wheel: zoom   Drag: pan (2D) / orbit (3D)\nRight drag: pan (3D)   1-7: field   V: 2D/3D");
    ImGui::End();
}

void App::drawStats(float x, float width, float height) {
    ImGui::SetNextWindowPos({x, 0});
    ImGui::SetNextWindowSize({width, height});
    ImGui::Begin("Stats", nullptr, ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoMove);
    const auto& g = solver_.grid();
    const float u = solver_.flow.uIn;

    ImGui::TextDisabled("PERFORMANCE");
    ImGui::Text("%.0f MLUPS", mlups_);
    ImGui::Text("%u steps / frame, %.1f ms GPU", running_ ? stepsPerFrame_ : 0u, simMs_);
    ImGui::Text("%.1fM cells, %s", double(solver_.totalCells()) / 1e6, precisionName(solver_.grid().precision));
    if (solver_.levels() > 0)
        ImGui::Text("%.1fM of them in %d finer grid%s", double(solver_.totalCells() - solver_.cells()) / 1e6,
                    solver_.levels(), solver_.levels() > 1 ? "s" : "");
    ImGui::Text("%.0f FPS", ImGui::GetIO().Framerate);
    ImGui::Text("t = %s (%llu steps)", formatSi(double(solver_.t) * dt_, "s").c_str(),
                (unsigned long long)solver_.t);
    if (realtime_) {
        const ImVec4 col = rtRatio_ >= 0.95f ? ImVec4(0.45f, 0.9f, 0.55f, 1) : ImVec4(1.f, 0.72f, 0.3f, 1);
        ImGui::TextColored(col, "Real time x%.2f, %.0f cells along the body", rtRatio_, rtLength_);
        if (rtRatio_ < 0.9f && glfwGetTime() > rtCalibrateUntil_)
            ImGui::TextColored(col, "Behind the clock: toggle Real time\noff and on to refit with fewer cells");
    }

    ImGui::Spacing();
    ImGui::TextDisabled("AERODYNAMICS");
    const double area = referenceArea();
    const double frontal = std::max(geometry_.frontalCells(), 1.0);
    const double q = 0.5 * u * u;
    const double cd = force_[0] / (q * area), cl = force_[1] / (q * area), cs = force_[2] / (q * area);
    const double qPhys = 0.5 * props_.rho * speed_ * speed_, aPhys = area * dx_ * dx_;
    ImGui::Text("C_D  %7.3f   drag %s", cd, formatSi(cd * qPhys * aPhys, "N").c_str());
    ImGui::Text("C_L  %7.3f   lift %s", cl, formatSi(cl * qPhys * aPhys, "N").c_str());
    ImGui::Text("C_S  %7.3f", cs);
    const double blockage = frontal / (double(g.ny) * g.nz);
    ImGui::Text("Reference: %s, %.0f cells", body_.shape == Shape::Wing ? "planform" : "frontal area", area);
    ImGui::Text("Blockage %.1f%%", 100 * blockage);
    if (!histCd_.empty()) {
        std::vector<float> v(histCd_.begin(), histCd_.end());
        ImGui::PlotLines("##cd", v.data(), int(v.size()), 0, "C_D history", FLT_MAX, FLT_MAX, {-1, 60});
        std::vector<float> l(histCl_.begin(), histCl_.end());
        ImGui::PlotLines("##cl", l.data(), int(l.size()), 0, "C_L history", FLT_MAX, FLT_MAX, {-1, 60});
    }

    ImGui::Spacing();
    ImGui::TextDisabled("FLOW");
    ImGui::Text("Re requested  %s", formatSi(reRequested_, "").c_str());
    ImGui::Text("Re simulated  %s", formatSi(reSimulated_, "").c_str());
    const bool gas = solver_.grid().gas;
    if (gas) ImGui::Text("Mach  %.3f    gamma  %.2f", mach_, solver_.flow.gamma);
    else     ImGui::Text("Mach  %.3f    tau  %.6f", mach_, solver_.flow.tau);
    // Dynamic pressure, and the temperature the flow reaches where it is
    // brought to rest (stagnation): T0 = T + V^2 / (2 cp).
    ImGui::Text("q %s   T0 %.1f C", formatSi(0.5 * props_.rho * speed_ * speed_, "Pa").c_str(),
                ambient_.T + double(speed_) * speed_ / (2.0 * props_.cp) - 273.15);
    ImGui::Text("dx %s   dt %s", formatSi(dx_, "m").c_str(), formatSi(dt_, "s").c_str());
    ImGui::Text("Peak |u| = %.2f x inlet", stats_.maxU / std::max(u, 1e-6f));
    // The compressible solver writes 3 (p - p_inf) where the other has rho - 1.
    if (gas) ImGui::Text("Mean pressure %.4f of ambient", 1.f + (stats_.rhoMean - 1.f) / 3.f * solver_.flow.gamma * mach_ * mach_ / (u * u));
    else     ImGui::Text("Mean density %.4f", stats_.rhoMean);
    if (!histResidual_.empty()) {
        std::vector<float> v(histResidual_.begin(), histResidual_.end());
        ImGui::PlotLines("##res", v.data(), int(v.size()), 0, "log10 residual", FLT_MAX, FLT_MAX, {-1, 60});
    }

    ImGui::Spacing();
    ImGui::TextDisabled("ACCURACY");
    const ImVec4 warn{1.f, 0.72f, 0.3f, 1.f};
    const float across = body_.length * solver_.fineScale();
    if (across < 32) ImGui::TextColored(warn, "%.0f cells across the body: forces\nneed >= 32 to be quantitative", across);
    else ImGui::Text("%.0f cells across the body", across);
    if (tauClamped_ && solver_.flow.smagorinsky == 0)
        ImGui::TextColored(warn, "Laminar: simulating Re %s, the most\nthis grid resolves without a turbulence\n"
                                 "model (Auto or LES for the full Re)", formatSi(reSimulated_, "").c_str());
    else if (tauClamped_)
        ImGui::TextColored(warn, "Simulating Re %s: beyond it the\nmolecular viscosity is too small to\n"
                                 "represent; the LES eddy viscosity\ndominates, so results barely change",
                           formatSi(reSimulated_, "").c_str());
    if (gas)
        ImGui::TextColored(warn, "%s", mach_ < 0.3f
            ? "Compressible solver below Mach 0.3:\nthe low-speed one is faster and more\naccurate here"
            : "Compressible: shocks and pressure drag\nare good, friction and separation at\nhigh Re are rough (no turbulence model)");
    else if (reSimulated_ > 2e4)
        ImGui::TextColored(warn, solver_.flow.wallModel
            ? "High Re: wall model on. Wing lift is good\nup to about 12 deg; drag comes out far too\nlow below 128 cells along the chord"
            : "High Re: boundary layers are\nunresolved (no wall model); trust\ntrends and wakes, not absolute C_D");
    if (road_) ImGui::TextColored(warn, "Road: gaps under the body thinner\nthan 4 cells (%s) are closed",
                                  formatSi(4.0 * dx_ / solver_.fineScale(), "m").c_str());
    if (road_ && gas) ImGui::TextColored(warn, "Compressible: the road is frictionless");
    if (mach_ > 0.3f && !gas && props_.gamma > 0)
        ImGui::TextColored(warn, "Mach %.2f: this solver has no\ncompressibility%s", mach_,
                           realtime_ ? " (real time)" : ";\nset Solver to Auto");
    if (!props_.warning.empty()) ImGui::TextColored(warn, "Fluid: %s", props_.warning.c_str());
    if (blockage > 0.1) ImGui::TextColored(warn, "Blockage %.0f%%: tunnel walls\ninflate the forces", 100 * blockage);

    if (glfwGetTime() < statusUntil_) {
        ImGui::Spacing();
        ImGui::TextWrapped("%s", status_.c_str());
    }
    ImGui::End();
}

void App::drawViewport(float x, float width, float height) {
    ImGui::SetNextWindowPos({x, 0});
    ImGui::SetNextWindowSize({width, height});
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, {0, 0});
    ImGui::Begin("Viewport", nullptr, ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoMove
                                      | ImGuiWindowFlags_NoScrollWithMouse | ImGuiWindowFlags_NoBringToFrontOnFocus);
    const ImVec2 avail = ImGui::GetContentRegionAvail();
    const ImVec2 fbScale = ImGui::GetIO().DisplayFramebufferScale;
    // Render at the panel's real pixel size: the viewport has no fixed
    // resolution, it is always exactly as sharp as the screen.
    viewportW_ = std::max(1.f, avail.x * fbScale.x);
    viewportH_ = std::max(1.f, avail.y * fbScale.y);
    if (fitPending_) {
        fitView();
        if (startZoom_ != 1.f) {
            // A start-up zoom looks at the body, not the middle of the tunnel.
            const glm::vec3 c = body_.center;
            view_.center = view_.axis == 2 ? glm::vec2(c.x, c.y) : view_.axis == 1 ? glm::vec2(c.x, c.z)
                                                                                  : glm::vec2(c.z, c.y);
            view_.target = c;
        }
        view_.cellsPerPixel /= startZoom_;
        view_.distance /= startZoom_;
        startZoom_ = 1.f;
        fitPending_ = false;
    }
    const ImVec2 origin = ImGui::GetCursorScreenPos();
    const uint32_t slot = uint32_t(frameCount_ % Solver::kSlots);
    if (renderer_.texture(slot))
        ImGui::Image(ImTextureRef(ImTextureID(renderer_.texture(slot))), avail);
    else
        ImGui::Dummy(avail);
    tag("Viewport");
    handleViewportInput(avail.x, avail.y);

    // Colour range in lattice units, from the inlet speed and body size.
    const float u = solver_.flow.uIn, L = std::max(body_.length, 1.f);
    const bool gas = solver_.grid().gas;
    const float tInf = gas ? u * u / (solver_.flow.gamma * mach_ * mach_) : 1.f;     // p / rho of the wind
    if (autoRange_) {
        switch (view_.field) {
        case Field::Speed:      view_.lo = 0; view_.hi = 1.5f * u * std::min(rangeScale_, 4.f); break;
        case Field::Pressure:   view_.hi = (gas ? 0.8f : 0.5f) * u * u * rangeScale_; view_.lo = -view_.hi; break;
        case Field::Vorticity:  view_.hi = 12.f * u / L * rangeScale_; view_.lo = -view_.hi; break;
        case Field::QCriterion: view_.hi = 40.f * (u / L) * (u / L) * rangeScale_; view_.lo = -view_.hi; break;
        case Field::Mach:       view_.lo = 0; view_.hi = 1.5f * mach_ * rangeScale_; break;
        case Field::Temperature: {      // up to the stagnation temperature
            const float rise = 0.5f * (solver_.flow.gamma - 1.f) * mach_ * mach_ * rangeScale_;
            view_.lo = std::max(1.f - 0.3f * rise, 0.f) * tInf; view_.hi = (1.f + rise) * tInf;
            break;
        }
        case Field::Schlieren:  view_.lo = 0; view_.hi = 0.4f * rangeScale_; break;
        }
    }

    // Colour bar with physical units.
    ImDrawList* dl = ImGui::GetWindowDrawList();
    const ImVec2 bar0{origin.x + 20, origin.y + avail.y - 46}, bar1{bar0.x + 260, bar0.y + 14};
    dl->AddRectFilled({bar0.x - 10, bar0.y - 26}, {bar1.x + 10, bar1.y + 22}, IM_COL32(10, 12, 16, 190), 4);
    const int n = 64;
    for (int i = 0; i < n; ++i) {
        const float t0 = float(i) / n, t1 = float(i + 1) / n;
        const int grey = int(242 * std::exp(-3.f * t0));
        const ImU32 c = view_.field == Field::Schlieren ? IM_COL32(grey, grey, grey, 255)
                      : view_.field == Field::Speed || view_.field > Field::QCriterion ? turboColour(t0) : divergingColour(t0);
        dl->AddRectFilled({bar0.x + (bar1.x - bar0.x) * t0, bar0.y}, {bar0.x + (bar1.x - bar0.x) * t1, bar1.y}, c);
    }
    auto phys = [&](float v) -> std::string {
        // Lattice pressure p - p0 = (rho - 1)/3 scales with the dynamic
        // pressure: p - p_inf = (v / (u^2/2)) * rho V^2 / 2.
        const double gauge = v / (0.5 * u * u) * 0.5 * props_.rho * speed_ * speed_;
        switch (view_.field) {
        case Field::Speed:     return formatSi(v / u * speed_, "m/s");
        case Field::Pressure:  return absolutePressure_ ? formatSi((ambient_.p + gauge) / 1000.0, "kPa")
                                                       : formatSi(gauge, "Pa");
        case Field::Vorticity: return formatSi(dt_ > 0 ? v / dt_ : 0, "1/s");
        case Field::QCriterion: return formatSi(dt_ > 0 ? v / (dt_ * dt_) : 0, "1/s^2");
        case Field::Mach:        return formatSi(v, "");
        case Field::Temperature: return formatSi(v / tInf * ambient_.T - 273.15, "C");
        default:                 return formatSi(v * props_.rho / dx_, "kg/m^4");
        }
    };
    const char* names[] = {"Speed", absolutePressure_ ? "Pressure (absolute)" : "Pressure p - p_inf",
                           "Vorticity (slice normal)", "Q-criterion", "Mach number", "Temperature", "Density gradient"};
    dl->AddText({bar0.x, bar0.y - 22}, IM_COL32(220, 222, 228, 255), names[int(view_.field)]);
    dl->AddText({bar0.x, bar1.y + 3}, IM_COL32(200, 202, 208, 255), phys(view_.lo).c_str());
    const std::string hi = phys(view_.hi);
    dl->AddText({bar1.x - ImGui::CalcTextSize(hi.c_str()).x, bar1.y + 3}, IM_COL32(200, 202, 208, 255), hi.c_str());

    // Scale bar in the slice view: a round number of cells and metres.
    if (view_.mode3d == 0 && dx_ > 0) {
        const float cellsPerPoint = view_.cellsPerPixel * fbScale.x;
        const float target = 120.f * cellsPerPoint;                // ~120 points long
        const float p10 = std::pow(10.f, std::floor(std::log10(target)));
        const float cells = target / p10 >= 5 ? 5 * p10 : target / p10 >= 2 ? 2 * p10 : p10;
        const float len = cells / cellsPerPoint;
        const ImVec2 s0{origin.x + avail.x - len - 24, origin.y + avail.y - 30};
        dl->AddLine(s0, {s0.x + len, s0.y}, IM_COL32(230, 230, 235, 255), 2);
        char buf[64];
        std::snprintf(buf, sizeof buf, "%g cells = %s", cells, formatSi(cells * dx_, "m").c_str());
        dl->AddText({s0.x + len - ImGui::CalcTextSize(buf).x, s0.y - 20}, IM_COL32(230, 230, 235, 255), buf);
        char zoom[48];
        std::snprintf(zoom, sizeof zoom, "%.2f px / cell", 1.f / view_.cellsPerPixel);
        dl->AddText({origin.x + avail.x - ImGui::CalcTextSize(zoom).x - 24, origin.y + 12},
                    IM_COL32(180, 182, 190, 255), zoom);
    }
    ImGui::End();
    ImGui::PopStyleVar();
}

void App::handleViewportInput(float w, float h) {
    if (!ImGui::IsItemHovered()) return;
    const ImGuiIO& io = ImGui::GetIO();
    const ImVec2 fb = io.DisplayFramebufferScale;
    const ImVec2 itemMin = ImGui::GetItemRectMin();
    // Cursor relative to the viewport centre, in rendered pixels.
    const float cx = (io.MousePos.x - itemMin.x - 0.5f * w) * fb.x;
    const float cy = (io.MousePos.y - itemMin.y - 0.5f * h) * fb.y;

    if (view_.mode3d == 0) {
        if (io.MouseWheel != 0) {
            // Zoom about the cursor: the plane point under it stays put.
            const glm::vec2 under = view_.center + glm::vec2(cx, -cy) * view_.cellsPerPixel;
            view_.cellsPerPixel = std::clamp(view_.cellsPerPixel * std::pow(0.85f, io.MouseWheel), 1e-3f, 64.f);
            view_.center = under - glm::vec2(cx, -cy) * view_.cellsPerPixel;
        }
        if (ImGui::IsMouseDragging(ImGuiMouseButton_Left, 0) || ImGui::IsMouseDragging(ImGuiMouseButton_Right, 0))
            view_.center -= glm::vec2(io.MouseDelta.x * fb.x, -io.MouseDelta.y * fb.y) * view_.cellsPerPixel;
    } else {
        if (io.MouseWheel != 0) view_.distance = std::clamp(view_.distance * std::pow(0.88f, io.MouseWheel), 2.f, 1e5f);
        if (ImGui::IsMouseDragging(ImGuiMouseButton_Left, 0)) {
            view_.yaw += io.MouseDelta.x * 0.3f;
            view_.pitch = std::clamp(view_.pitch + io.MouseDelta.y * 0.3f, -89.f, 89.f);
        }
        if (ImGui::IsMouseDragging(ImGuiMouseButton_Right, 0)) {
            const float yaw = glm::radians(view_.yaw), pitch = glm::radians(view_.pitch);
            const glm::vec3 fwd = -glm::vec3(std::cos(pitch) * std::cos(yaw), std::sin(pitch), std::cos(pitch) * std::sin(yaw));
            const glm::vec3 r = glm::normalize(glm::cross(fwd, glm::vec3(0, 1, 0)));
            const glm::vec3 up = glm::cross(r, fwd);
            const float k = view_.distance * 0.0015f;
            view_.target += (-io.MouseDelta.x * r + io.MouseDelta.y * up) * k;
        }
    }
}

void App::handleKeys() {
    const ImGuiIO& io = ImGui::GetIO();
    if (io.WantTextInput) return;
    if (ImGui::IsKeyPressed(ImGuiKey_Space, false)) running_ = !running_;
    if (ImGui::IsKeyPressed(ImGuiKey_R, false)) resetRequested_ = true;
    if (ImGui::IsKeyPressed(ImGuiKey_V, false)) view_.mode3d ^= 1;
    if (ImGui::IsKeyPressed(ImGuiKey_H, false) || ImGui::IsKeyPressed(ImGuiKey_Home, false)) fitView();
    if (ImGui::IsKeyPressed(ImGuiKey_S, false)) snapshot();
    const ImGuiKey fieldKeys[] = {ImGuiKey_1, ImGuiKey_2, ImGuiKey_3, ImGuiKey_4, ImGuiKey_5, ImGuiKey_6, ImGuiKey_7};
    for (int i = 0; i < (solver_.grid().gas ? 7 : 4); ++i) if (ImGui::IsKeyPressed(fieldKeys[i], false)) view_.field = Field(i);
    const float stepSize = io.KeyShift ? 10.f : 1.f;
    const auto& g = solver_.grid();
    const float axisLen = float(view_.axis == 0 ? g.nx : view_.axis == 1 ? g.ny : g.nz);
    if (ImGui::IsKeyPressed(ImGuiKey_LeftBracket))  view_.slice = std::max(0.f, view_.slice - stepSize);
    if (ImGui::IsKeyPressed(ImGuiKey_RightBracket)) view_.slice = std::min(axisLen - 1, view_.slice + stepSize);
}

void App::loadMeshFile(const std::string& path) {
    std::vector<Triangle> tris;
    std::string err;
    MeshReport report;
    if (!loadMesh(path, tris, err, &report)) {
        status_ = "Could not load " + path + ": " + err;
        statusUntil_ = glfwGetTime() + 6;
        return;
    }
    meshName_ = std::filesystem::path(path).filename().string() + "  (" + std::to_string(tris.size()) + " triangles)";
    meshNote_ = report.watertight()
        ? "Closed surface: exact voxelization."
        : "Not watertight (" + std::to_string(report.openEdges) + " open edges): shrink-wrapped, "
          "surfaces offset ~0.9 cells.";
    meshNote_ += "\nOriented: " + report.alignment + ". Yaw 180 if it faces backwards.";
    geometry_.setMesh(std::move(tris), report.watertight());
    if (report.metres) {
        length_ = float(report.extent);       // glTF is in metres: real size
        updateScaling();
    }
    if (realtime_) { planRealtime(rtThroughput_); rebuildRequested_ = true; }
    body_.shape = Shape::Mesh;
    wallModel_ = false;
    body_.pitch = body_.yaw = body_.roll = 0;
    placeOnRoad();
    geometryDirty_ = true;
    resetRequested_ = true;     // new body: start from a clean flow (see the shape combo)
    status_ = "Loaded " + meshName_;
    statusUntil_ = glfwGetTime() + 4;
}

void App::saveCapture(const std::string& path, uint32_t width, uint32_t height) {
    vmaInvalidateAllocation(ctx_.vma, captureBuf_.alloc, 0, VK_WHOLE_SIZE);
    std::vector<uint8_t> px(size_t(width) * height * 4);
    std::memcpy(px.data(), captureBuf_.map, px.size());
    for (size_t i = 0; i < px.size(); i += 4) std::swap(px[i], px[i + 2]);   // BGRA -> RGBA
    const bool ok = stbi_write_png(path.c_str(), int(width), int(height), 4, px.data(), int(width) * 4) != 0;
    if (uiTest_) return;
    std::printf("%s %s (%u x %u)\n", ok ? "captured" : "capture failed:", path.c_str(), width, height);
    const double wall = glfwGetTime() - captureWall0_;
    if (wall > 0 && solver_.t > captureSteps0_)
        std::printf("sustained %.0f MLUPS over the second half, rendering included (%.0f steps/s, %.0f FPS)\n",
                    double(solver_.updatesPerStep()) * double(solver_.t - captureSteps0_) / wall * 1e-6,
                    double(solver_.t - captureSteps0_) / wall, 0.5 * captureFrames_ / wall);
}

void App::snapshot() {
    std::filesystem::create_directories("snapshots");
    const std::time_t now = std::time(nullptr);
    char name[64];
    std::strftime(name, sizeof name, "snapshots/tunnel_%Y%m%d_%H%M%S.png", std::localtime(&now));
    const uint32_t last = uint32_t((frameCount_ + Solver::kSlots - 1) % Solver::kSlots);
    const bool ok = renderer_.savePng(last, name);
    status_ = ok ? std::string("Saved ") + name : "Snapshot failed";
    statusUntil_ = glfwGetTime() + 4;
}

} // namespace wt
