const menuToggle = document.querySelector("#nav_menu .home-menu-toggle");

if (menuToggle) {
    const menu = menuToggle.closest("nav");
    menuToggle.hidden = false;

    menuToggle.addEventListener("click", () => {
        const isOpen = menuToggle.getAttribute("aria-expanded") === "true";
        menuToggle.setAttribute("aria-expanded", String(!isOpen));
    });

    menu.addEventListener("keydown", (event) => {
        if (event.key === "Escape" && menuToggle.getAttribute("aria-expanded") === "true") {
            menuToggle.setAttribute("aria-expanded", "false");
            if (menuToggle.getClientRects().length) menuToggle.focus();
        }
    });
}
