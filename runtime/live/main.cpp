#include "present.hpp"
#include <chrono>
#include <thread>
#include <windowsx.h>

static LRESULT CALLBACK windowProc(HWND hwnd,UINT msg,WPARAM key,LPARAM arg) {
    auto p=reinterpret_cast<Player*>(GetWindowLongPtrW(hwnd,GWLP_USERDATA));
    if (!p) return DefWindowProcW(hwnd,msg,key,arg);
    static POINT last{};
    switch(msg) {
    case WM_CLOSE: PostQuitMessage(0); return 0;
    case WM_SIZE: p->resize=true; return 0;
    case WM_ERASEBKGND: return 1;
    case WM_LBUTTONDOWN:
        SetCapture(hwnd); last={GET_X_LPARAM(arg),GET_Y_LPARAM(arg)}; return 0;
    case WM_LBUTTONUP: ReleaseCapture(); return 0;
    case WM_MOUSEMOVE:
        if (GetCapture()==hwnd) {
            POINT now{GET_X_LPARAM(arg),GET_Y_LPARAM(arg)};
            p->scene.yaw-=(now.x-last.x)*.008f;
            p->scene.pitch=std::clamp(p->scene.pitch+(now.y-last.y)*.005f,-.3f,.65f);
            last=now;
        }
        return 0;
    case WM_MOUSEWHEEL:
        p->scene.zoom=std::clamp(p->scene.zoom*std::pow(1.1f,GET_WHEEL_DELTA_WPARAM(key)/120.f),.55f,3.f);
        return 0;
    case WM_KEYDOWN:
        if (key==VK_ESCAPE) PostQuitMessage(0);
        if (key==VK_SPACE && !(arg&(1<<30))) p->paused=!p->paused;
        if (key=='S' && p->scene.animated && !(arg&(1<<30))) p->slow=!p->slow;
        if (key=='R') {
            p->reset=true; p->scene.zoom=1; p->scene.yaw=.10f; p->scene.pitch=.11f;
        }
        if (key==VK_LEFT || key==VK_RIGHT) p->scene.yaw+=key==VK_LEFT?-.08f:.08f;
        return 0;
    }
    return DefWindowProcW(hwnd,msg,key,arg);
}

int wmain(int argc,wchar_t** argv) try {
    require(argc==3,"Expected a capture directory and live or verify");
    fs::path capture=argv[1];
    std::wstring mode=argv[2];
    Scene scene(capture,mode==L"verify9" || mode==L"live9");
    Player player(scene);
    player.verify=mode==L"verify" || mode==L"verify9";
    player.slow=player.verify && scene.animated;
    if (player.verify) player.history.open("state.bin",std::ios::binary);
    SetProcessDPIAware();
    WNDCLASSW wc{};
    wc.lpszClassName=L"DrawBloodLive"; wc.hInstance=GetModuleHandleW(nullptr);
    wc.lpfnWndProc=windowProc; wc.hCursor=LoadCursor(nullptr,IDC_ARROW);
    require(RegisterClassW(&wc),"Failed to register window");
    RECT desktop{};
    SystemParametersInfoW(SPI_GETWORKAREA,0,&desktop,0);
    int h=std::min(960L,desktop.bottom-desktop.top-100);
    int w=std::min(850L,desktop.right-desktop.left-80);
    HWND hwnd=CreateWindowW(wc.lpszClassName,L"Buddy  |  DrawBlood  |  RTX 4090",WS_OVERLAPPEDWINDOW,
        (desktop.right+desktop.left-w)/2,(desktop.bottom+desktop.top-h)/2,w,h,nullptr,nullptr,wc.hInstance,nullptr);
    require(hwnd,"Failed to create window");
    SetWindowLongPtrW(hwnd,GWLP_USERDATA,reinterpret_cast<LONG_PTR>(&player));
    player.init(hwnd,player.verify);
    player.setupSolver();
    player.setupMesh(capture,player.verify);
    ShowWindow(hwnd,SW_SHOW);
    UpdateWindow(hwnd);
    using Clock=std::chrono::steady_clock;
    auto start=Clock::now(), last=start, tick=start;
    u32 prior=0;
    bool running=true;
    while (running) {
        MSG msg;
        while (PeekMessageW(&msg,nullptr,0,0,PM_REMOVE)) {
            if (msg.message==WM_QUIT) running=false;
            TranslateMessage(&msg);
            DispatchMessageW(&msg);
        }
        if (!running) break;
        if (IsIconic(hwnd)) { WaitMessage(); tick=Clock::now(); continue; }
        player.render();
        if (player.verify && player.shown==(scene.animated?864u:432u)) {
            SetWindowPos(hwnd,nullptr,0,0,w-50,h-50,SWP_NOZORDER|SWP_NOMOVE|SWP_NOACTIVATE);
        }
        if (player.verify && player.shown>=(scene.animated?1020u:510u)) break;
        auto now=Clock::now();
        double seconds=std::chrono::duration<double>(now-last).count();
        if (seconds>=1) {
            int fps=int((player.shown-prior)/seconds+.5);
            auto title=std::wstring(scene.animated?L"Buddy   |   GPU skinning   |   RTX 4090   |   ":L"Buddy   |   DrawBlood   |   RTX 4090   |   ")+
                (player.paused?L"Paused":std::to_wstring(fps)+L" fps")+L"   |   Space: pause    R: reset";
            if (scene.animated) title+=player.slow?L"    S: normal speed":L"    S: slow motion";
            SetWindowTextW(hwnd,title.c_str());
            if (player.verify || prior==0 || player.shown/1800!=prior/1800)
                trace<<"PRESENT|"<<player.shown<<"|"<<player.frame<<"|"<<fps<<std::endl;
            prior=player.shown; last=now;
        }
        tick+=std::chrono::nanoseconds(16666667);
        if (now>tick+std::chrono::milliseconds(50)) tick=now;
        std::this_thread::sleep_until(tick);
    }
    player.dropChain();
    player.closeRenderer();
    DestroyWindow(hwnd);
    trace<<"DONE|"<<player.shown<<"|"<<std::chrono::duration<double>(Clock::now()-start).count()<<std::endl;
    return 0;
} catch(const std::exception& error) {
    trace<<"ERROR|"<<error.what()<<std::endl;
    return 1;
}
