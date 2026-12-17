// Users must subscribe to this channel before the unlocked content step completes.
const YT_CHANNEL_URL = "https://www.youtube.com/@nebulamedia-u8b";
// Seconds the "Continue" button stays disabled after the Subscribe button is clicked.
const SUBSCRIBE_WAIT_SECONDS = 8;
let subscribeTimerId = null;

window.onload = () => {
    injectModal(); // Inject modal on page load
    checkCookie(); // Check if the cookie is set and update UI accordingly
};


 // this is not working, https isn't working
 function getData() {
    const url = "https://18.221.239.84:5000/get_hash";
    fetch(url)
    .then(response => {
        if (response.ok) {
            return response.json(); 
        } else {
            throw new Error('Network response was not ok'); 
        }
    })
    .then(data => console.log(data))
    .catch(error => console.error('There was a problem with the fetch operation:', error));
  }

const injectModal = () => {
    // Check if a <style> tag already exists
    let style = document.querySelector('style');

    if (!style) {
        // If no <style> tag exists, create one
        style = document.createElement('style');
        document.head.appendChild(style);
    }

    // Add the modal styles to the existing <style> tag or the new one
    style.textContent += `
        .content-locker-modal {
            display: block;
            position: fixed;
            z-index: 999;
            left: 0;
            top: 0;
            width: 100%;
            height: 100%;
            background-color: rgba(0, 0, 0, 0.7);
            display: flex;
            justify-content: center;
            align-items: center;
        }
        .content-locker-modal-content {
            background-color: #fff;
            padding: 20px;
            border-radius: 8px;
            box-shadow: 0 5px 15px rgba(0, 0, 0, 0.3);
            text-align: center;
        }
        .content-locker-blurred {
            filter: blur(8px);
            pointer-events: none;
        }
        .content-locker-hidden {
            display: none;
        }
        .content-locker-subscribe-btn {
            background-color: #ff0000;
            color: #fff;
            border: none;
            padding: 10px 18px;
            border-radius: 4px;
            cursor: pointer;
            font-weight: bold;
            font-size: 1em;
        }
        .content-locker-hint {
            font-size: 0.85em;
            color: #555;
            margin-top: 12px;
        }
        #subscribe-continue-btn {
            margin-top: 16px;
        }
        #subscribe-continue-btn:disabled {
            opacity: 0.5;
            cursor: not-allowed;
        }
    `;

    // Create the modal HTML structure
    const modalHTML = `
        <div id="content-locker-modal" class="content-locker-modal">
            <div class="content-locker-modal-content">
                <div id="content-locker-code-step">
                    <h2>Enter the code to access the course content</h2>
                    <input type="text" id="unlock-code" placeholder="Enter unlock code" tabindex="1">
                    <button onclick="checkUnlockCode()" tabindex="2">Unlock</button>
                </div>
                <div id="content-locker-subscribe-step" class="content-locker-hidden">
                    <h2>One last step!</h2>
                    <p>Please subscribe to our YouTube channel to unlock the course content.</p>
                    <a href="${YT_CHANNEL_URL}" target="_blank" rel="noopener noreferrer" onclick="handleSubscribeClick()">
                        <button type="button" class="content-locker-subscribe-btn" tabindex="1">Subscribe on YouTube</button>
                    </a>
                    <br>
                    <button id="subscribe-continue-btn" onclick="confirmSubscribed()" disabled tabindex="2">I've Subscribed - Continue</button>
                    <p id="subscribe-hint" class="content-locker-hint">Click "Subscribe on YouTube" first, then wait a few seconds.</p>
                </div>
            </div>
        </div>
    `;

    // Append the modal structure just below the body tag
    document.body.insertAdjacentHTML('afterbegin', modalHTML);
    console.log("Modal injected into the DOM");

    // Enter key in the input submits the code, same as clicking Unlock
    document.getElementById("unlock-code").addEventListener("keydown", (event) => {
        if (event.key === "Enter") {
            checkUnlockCode();
        }
    });
};

// Function to add blurred class to all elements except the modal itself
// and the site-notice-banner.js disclosure banner (which must stay usable
// so visitors can dismiss it even while the course content is locked).
const addBlurredContentClass = () => {
    Array.from(document.body.children).forEach((child) => {
        if (child.id !== 'content-locker-modal' && child.id !== 'site-notice-banner') {
            child.classList.add('content-locker-blurred');
        }
    });
};

const unlockCourseContent = () => {
    document.getElementById('content-locker-modal').classList.add('content-locker-hidden');
    Array.from(document.body.children).forEach((child) => {
        child.classList.remove('content-locker-blurred');
    });
    document.body.removeAttribute('data-course-verification-pending');
    document.dispatchEvent(new Event('course-verified'));
};

const checkUnlockCode = () => {
    const enteredCode = document.getElementById("unlock-code").value;
    console.log("enteredCode: "+enteredCode)
    const passhash = CryptoJS.MD5(enteredCode).toString();
    //const verified_code = getData(), not working, needs to set up https on the EC2 instance
    console.log("passhash is: " + passhash)
    //console.log("verified code is:" + verified_code)
    const verified_code = "499bf44012dc5d16df28a4b2578410e2"
    if (passhash === verified_code) {
        document.cookie = "unlocked=true; path=/; max-age=" + (60 * 60 * 24 * 30); // Set cookie for 30 days
        showSubscribeStep();
    } else {
        alert("Incorrect code. Please try again.");
    }
};

const getCookieValue = (name) => {
    const cookieValue = document.cookie.split("; ").find(row => row.startsWith(name + "="));
    return cookieValue ? cookieValue.split("=")[1] : null;
};

// Swaps the modal from the code-entry step to the "subscribe on YouTube" step.
const showSubscribeStep = () => {
    document.getElementById("content-locker-code-step").classList.add("content-locker-hidden");
    document.getElementById("content-locker-subscribe-step").classList.remove("content-locker-hidden");
    document.getElementById("content-locker-modal").classList.remove("content-locker-hidden");
};

// There is no way to verify a real subscription from client-side JS without
// Google OAuth, so this starts a short wait after the Subscribe link is clicked
// before letting the user continue (a soft gate, not a real verification).
const handleSubscribeClick = () => {
    if (subscribeTimerId) {
        return;
    }
    const continueBtn = document.getElementById("subscribe-continue-btn");
    const hint = document.getElementById("subscribe-hint");
    let remaining = SUBSCRIBE_WAIT_SECONDS;
    continueBtn.disabled = true;
    hint.textContent = `Thanks! You can continue in ${remaining}s...`;
    subscribeTimerId = setInterval(() => {
        remaining -= 1;
        if (remaining <= 0) {
            clearInterval(subscribeTimerId);
            subscribeTimerId = null;
            continueBtn.disabled = false;
            hint.textContent = "Thanks for subscribing! You can continue now.";
        } else {
            hint.textContent = `Thanks! You can continue in ${remaining}s...`;
        }
    }, 1000);
};

const confirmSubscribed = () => {
    document.cookie = "yt_subscribed=true; path=/; max-age=" + (60 * 60 * 24 * 30); // Set cookie for 30 days
    unlockCourseContent();
};

const checkCookie = () => {
    const unlocked = getCookieValue("unlocked") === "true";
    const subscribed = getCookieValue("yt_subscribed") === "true";
    if (unlocked && subscribed) {
        unlockCourseContent();
    } else if (unlocked) {
        addBlurredContentClass(); // Blur content
        showSubscribeStep();
    } else {
        addBlurredContentClass(); // Blur content
        document.getElementById("unlock-code").focus(); // Put Tab focus on the code input first
    }
};

// TODO
// there is a file in the same level of the root is called course_authentication.py.
// Python flask server, and micro-controller and restful api.
// You can test it in local and make sure you also fake some emails in the students.json.
const authenticateUser = () => {

    //call webbertech.com/check_user
    if (Response.code == 200) {
        // go ahead
    } else if(Response.code = 404) {
        addBlurredContentClass(); // Blur content
    } 
};
