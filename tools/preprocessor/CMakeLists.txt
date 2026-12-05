cmake_minimum_required(VERSION 3.24)
project(SphPreProcessor VERSION 1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_AUTOMOC ON)
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)

find_package(Qt6 6.5 REQUIRED COMPONENTS Core Gui Widgets Network)

add_library(sph_core STATIC
    case.cpp
    stl.cpp
    workspace.cpp
    resultdata.cpp
    geometryai.cpp
    generator.cpp
    boundaries.cpp
)
target_link_libraries(sph_core PUBLIC Qt6::Core Qt6::Gui)
target_include_directories(sph_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_options(sph_core PRIVATE -Wall -Wextra)

add_executable(sph_deck_cli cli.cpp)
target_link_libraries(sph_deck_cli PRIVATE sph_core Qt6::Core)
target_compile_options(sph_deck_cli PRIVATE -Wall -Wextra)

add_library(sph_ui STATIC
    mainwindow.cpp
    mainwindow.h
    inspector.cpp
    inspector.h
    preview3d.cpp
    preview3d.h
    generatedialog.cpp
    generatedialog.h
    boundarydialog.cpp
    boundarydialog.h
    serverdialog.cpp
    serverdialog.h
    llmclient.cpp
    llmclient.h
    sshtools.cpp
    sshtools.h
    remotefolderdialog.cpp
    remotefolderdialog.h
    remoterundialog.cpp
    remoterundialog.h
    llmsettingsdialog.cpp
    llmsettingsdialog.h
    aigeometrydialog.cpp
    aigeometrydialog.h
    postview.cpp
    postview.h
    postpage.cpp
    postpage.h
    colormap.h
    theme.cpp
    theme.h
    uihelpers.h
)
target_link_libraries(sph_ui PUBLIC sph_core Qt6::Widgets Qt6::Gui Qt6::Network)
target_include_directories(sph_ui PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_options(sph_ui PRIVATE -Wall -Wextra)

qt_add_executable(sph_preprocessor main.cpp)
target_link_libraries(sph_preprocessor PRIVATE sph_ui)
target_compile_options(sph_preprocessor PRIVATE -Wall -Wextra)

add_executable(sph_ui_test uitest.cpp)
target_link_libraries(sph_ui_test PRIVATE sph_ui Qt6::Widgets)
target_compile_options(sph_ui_test PRIVATE -Wall -Wextra)

if(WIN32)
    target_link_libraries(sph_ui PRIVATE dwmapi)
    set_target_properties(sph_preprocessor PROPERTIES WIN32_EXECUTABLE TRUE)
endif()
