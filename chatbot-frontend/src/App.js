import React, { useState } from 'react';
import jsPDF from 'jspdf';

const API_URL = process.env.REACT_APP_API_URL || 'http://localhost:8000';

// The backend only needs the text of the previous scene, not the big base64 image
const sceneForBackend = (scene) => {
  if (!scene) return null;
  const { image, ...rest } = scene;
  return rest;
};

function App() {
  const [messages, setMessages] = useState([{
    text: "Welcome to PROST! 🌟 Start your story by describing the first scene!",
    sender: 'system',
    timestamp: new Date().toLocaleTimeString()
  }]);
  const [userInput, setUserInput] = useState('');
  const [storySequence, setStorySequence] = useState([]);
  const [isGenerating, setIsGenerating] = useState(false);
  const [selectedOptions, setSelectedOptions] = useState(new Set());
  const [lastSentPrompt, setLastSentPrompt] = useState('');
  const [inputDisabled, setInputDisabled] = useState(false);

  const generateComicBookPDF = async (sequence) => {
    const pdf = new jsPDF('l', 'mm', 'a4');
    
    const pageWidth = pdf.internal.pageSize.getWidth();
    const pageHeight = pdf.internal.pageSize.getHeight();
    
    // Cover page
    pdf.setFillColor(230, 230, 250);
    pdf.rect(0, 0, pageWidth, pageHeight, 'F');
    
    pdf.setFont('helvetica', 'bold');
    pdf.setFontSize(40);
    pdf.setTextColor(70, 70, 180);
    pdf.text('Your Story Adventure', pageWidth/2, 40, { align: 'center' });
    
    pdf.setFontSize(16);
    pdf.setTextColor(100, 100, 100);
    pdf.text('Created with PROST', pageWidth/2, 55, { align: 'center' });
    pdf.text(new Date().toLocaleDateString(), pageWidth/2, 65, { align: 'center' });

    sequence.forEach((scene, index) => {
      pdf.addPage();
      
      // Page border
      pdf.setDrawColor(50, 50, 50);
      pdf.setLineWidth(2);
      pdf.rect(10, 10, pageWidth - 20, pageHeight - 20);
      
      const panelMargin = 15;
      const panelWidth = pageWidth - (2 * panelMargin);
      const panelHeight = pageHeight - (2 * panelMargin);
      
      // Panel background
      pdf.setFillColor(250, 250, 250);
      pdf.rect(panelMargin, panelMargin, panelWidth, panelHeight, 'F');
      
      // Image
      const imgData = `data:image/png;base64,${scene.image}`;
      const imageMargin = 20;
      const imageWidth = pageWidth - (2 * imageMargin);
      const imageHeight = (pageHeight * 0.6);
      pdf.addImage(imgData, 'PNG', imageMargin, imageMargin, imageWidth, imageHeight);
      
      // Caption
      const captionY = imageMargin + imageHeight + 10;
      pdf.setFillColor(245, 245, 245);
      pdf.setDrawColor(70, 70, 180);
      pdf.setLineWidth(1);
      
      pdf.setFont('helvetica', 'bold');
      pdf.setFontSize(16);
      pdf.setTextColor(50, 50, 50);
      
      const splitCaption = pdf.splitTextToSize(scene.caption, pageWidth - (2 * imageMargin));
      const captionHeight = splitCaption.length * 8;
      
      pdf.roundedRect(
        imageMargin, 
        captionY - 5, 
        imageWidth, 
        captionHeight + 10, 
        3, 
        3, 
        'FD'
      );
      
      pdf.text(splitCaption, pageWidth/2, captionY + 5, { align: 'center' });
      
      // Page number
      pdf.setFont('helvetica', 'bold');
      pdf.setFontSize(12);
      pdf.setTextColor(100, 100, 100);
      pdf.text(
        `${index + 1}/${sequence.length}`,
        pageWidth - 20,
        pageHeight - 15
      );
    });
    
    pdf.save('your-story.pdf');
  };

  const checkCoherence = async (previousScene, newPrompt) => {
    try {
      const response = await fetch(`${API_URL}/check-coherence`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
        },
        body: JSON.stringify({
          previous_scene: sceneForBackend(previousScene),
          new_prompt: newPrompt
        }),
      });

      if (!response.ok) throw new Error('Failed to check coherence');
      const data = await response.json();
      return data.isCoherent;
    } catch (error) {
      console.error('Error:', error);
      throw error;
    }
  };

  const generateScene = async (prompt, previousScene = null, skipCoherence = false) => {
    try {
      const response = await fetch(`${API_URL}/generate-scene`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
        },
        body: JSON.stringify({
          prompt,
          previous_scene: sceneForBackend(previousScene),
          skip_coherence: skipCoherence
        }),
      });

      if (!response.ok) throw new Error('Failed to generate scene');
      const data = await response.json();
      // The backend answers HTTP 200 even when generation fails, so check its status field
      if (data.status !== 'success' || !data.image) {
        throw new Error(data.error_message || `Generation failed (${data.status})`);
      }
      return {
        image: data.image,
        caption: data.caption,
        emotion: data.emotion,
        timestamp: new Date().toLocaleTimeString(),
        originalPrompt: prompt
      };
    } catch (error) {
      console.error('Error:', error);
      throw error;
    }
  };

  const handleSendMessage = async (e, lastPrompt, skipCoherence = false) => {
    if (e) {
      e.preventDefault();
      setLastSentPrompt(userInput.trim());
    }
    const inputToUse = lastPrompt || userInput.trim();
    if (!inputToUse) return;

    const newMessage = {
      text: inputToUse,
      sender: 'user',
      timestamp: new Date().toLocaleTimeString()
    };

    setMessages(prev => [...prev, newMessage]);
    setUserInput('');

    const processingMessage = {
      text: "✨ Creating your scene...",
      sender: 'bot',
      timestamp: new Date().toLocaleTimeString(),
      isProcessing: true
    };
    setMessages(prev => [...prev, processingMessage]);

    try {
      setIsGenerating(true);
      setInputDisabled(true);
      
      if (storySequence.length > 0 && !skipCoherence) {
        const isCoherent = await checkCoherence(storySequence[storySequence.length - 1], inputToUse);
        
        if (!isCoherent) {
          setMessages(prev => [...prev.filter(msg => !msg.isProcessing), {
            text: "This scene doesn't seem to connect well with your previous scene. Would you like to:",
            sender: 'bot',
            timestamp: new Date().toLocaleTimeString(),
            coherenceOptions: true,
            options: [
              'Continue anyway',
              'Try a different scene',
              'Start new story'
            ],
            originalPrompt: inputToUse
          }]);
          return;
        }
      }

      const sceneData = await generateScene(inputToUse, 
        storySequence.length > 0 ? storySequence[storySequence.length - 1] : null,
        skipCoherence
      );
      
      setStorySequence(prev => [...prev, sceneData]);
      setMessages(prev => [...prev.filter(msg => !msg.isProcessing), 
        {
          text: "Here's your generated scene:",
          sender: 'bot',
          timestamp: new Date().toLocaleTimeString(),
          currentScene: sceneData
        },
        {
          text: "What would you like to do next?",
          sender: 'bot',
          timestamp: new Date().toLocaleTimeString(),
          sceneOptions: true,
          options: [
            'Add next scene',
            'Try again',
            'End story'
          ]
        }
      ]);
    } catch (error) {
      console.error('Scene generation failed:', error);
      setMessages(prev => [...prev.filter(msg => !msg.isProcessing), {
        text: `🎭 Oops! My creative spirits are a bit tired. Let's try again!\n(${error.message})`,
        sender: 'bot',
        timestamp: new Date().toLocaleTimeString(),
        isError: true,
        lastPrompt: inputToUse
      }]);
      setInputDisabled(false);
    } finally {
      setIsGenerating(false);
    }
  };

  const handleOptionSelect = async (option, messageIndex, originalPrompt) => {
    if (selectedOptions.has(messageIndex)) return;
    setSelectedOptions(prev => new Set([...prev, messageIndex]));

    switch (option) {
      case 'Try Again':
        setInputDisabled(false);
        handleSendMessage(null, originalPrompt);
        break;
      default:
        const userResponse = {
          text: option,
          sender: 'user',
          timestamp: new Date().toLocaleTimeString()
        };
        setMessages(prev => [...prev, userResponse]);

        switch (option) {
          case 'Continue anyway':
            setInputDisabled(false);
            // Skip the coherence check this time, otherwise the user gets the same question forever
            handleSendMessage(null, originalPrompt, true);
            break;
          case 'Try a different scene':
            setInputDisabled(false);
            setMessages(prev => [...prev, {
              text: "Please describe a different scene that better connects with the previous one.",
              sender: 'bot',
              timestamp: new Date().toLocaleTimeString()
            }]);
            break;
          case 'Start new story':
            setInputDisabled(false);
            setStorySequence([]);
            setMessages(prev => [...prev, {
              text: "Let's start fresh! Describe your first scene.",
              sender: 'bot',
              timestamp: new Date().toLocaleTimeString()
            }]);
            break;
          case 'Add next scene':
            setInputDisabled(false);
            setMessages(prev => [...prev, {
              text: "Great! Describe your next scene.",
              sender: 'bot',
              timestamp: new Date().toLocaleTimeString()
            }]);
            break;
          case 'Try again':
            setInputDisabled(false);
            // Remove the last scene from storySequence
            setStorySequence(prev => prev.slice(0, -1));
            // Remove the last two messages (options message and scene message)
            setMessages(prev => prev.slice(0, -2));
            // Generate new scene with the same prompt
            handleSendMessage(null, lastSentPrompt);
            break;
          case 'End story':
            if (storySequence.length > 0) {
              setMessages(prev => [...prev, {
                text: "Here's your completed story!",
                sender: 'bot',
                timestamp: new Date().toLocaleTimeString(),
                finalStory: true,
                sequence: storySequence
              }]);
            }
            break;
          default:
            break;
        }
    }
  };

  return (
    <div className="h-screen w-screen overflow-hidden bg-gradient-to-b from-blue-50 to-purple-50">
      <div className="h-full w-full flex flex-col">
        <div className="bg-white/80 backdrop-blur-sm border-b border-gray-200 p-4 flex items-center justify-center space-x-2">
          <h1 className="text-2xl font-bold bg-gradient-to-r from-blue-600 to-purple-600 bg-clip-text text-transparent">
            PROST
          </h1>
        </div>

        <div className="flex-1 overflow-y-auto p-4 space-y-4">
          <div className="max-w-4xl mx-auto">
            {messages.map((message, index) => (
              <div
                key={index}
                className={`flex ${message.sender === 'user' ? 'justify-end' : 'justify-start'} mb-4`}
              >
                <div
                  className={`max-w-[80%] rounded-2xl px-4 py-2 shadow-lg ${
                    message.sender === 'user'
                      ? 'bg-gradient-to-r from-blue-500 to-blue-600 text-white'
                      : 'bg-white/80 backdrop-blur-sm text-gray-800'
                  }`}
                >
                  <div className="text-sm whitespace-pre-line">{message.text}</div>

                  {message.isError && (
                    <div className="mt-4">
                      <button
                        onClick={() => handleOptionSelect('Try Again', index, message.lastPrompt)}
                        disabled={selectedOptions.has(index) || 
                                (lastSentPrompt && message.lastPrompt !== lastSentPrompt) || 
                                isGenerating}
                        className={`px-4 py-2 ${
                          selectedOptions.has(index) || 
                          (lastSentPrompt && message.lastPrompt !== lastSentPrompt) || 
                          isGenerating
                            ? 'bg-gray-100 text-gray-400 cursor-not-allowed'
                            : 'bg-red-100 hover:bg-red-200 text-red-800'
                        } rounded-full text-sm transition-colors`}
                      >
                        Try Again 🔄
                      </button>
                    </div>
                  )}

                  {(message.coherenceOptions || message.sceneOptions) && message.options && (
                    <div className="mt-4 flex flex-wrap gap-2">
                      {message.options.map((option, i) => (
                        <button
                          key={i}
                          onClick={() => handleOptionSelect(option, index, message.originalPrompt)}
                          disabled={selectedOptions.has(index)}
                          className={`px-4 py-2 ${
                            selectedOptions.has(index)
                              ? 'bg-gray-100 text-gray-400 cursor-not-allowed'
                              : 'bg-blue-100 hover:bg-blue-200 text-blue-800'
                          } rounded-full text-sm transition-colors`}
                        >
                          {option}
                        </button>
                      ))}
                    </div>
                  )}

                  {message.currentScene && (
                    <div className="mt-4">
                      <div className="bg-white/90 rounded-lg p-3 shadow-sm transform transition-all hover:scale-[1.02]">
                        <img 
                          src={`data:image/png;base64,${message.currentScene.image}`}
                          alt={message.currentScene.caption}
                          className="w-full h-48 object-cover rounded-lg mb-2"
                        />
                        <p className="text-sm font-medium text-gray-800">{message.currentScene.caption}</p>
                        <div className="flex items-center gap-2 mt-2">
                          <span className="text-xs px-2 py-1 bg-blue-50 rounded-full text-blue-600">
                            {message.currentScene.emotion}
                          </span>
                        </div>
                      </div>
                    </div>
                  )}

                  {message.finalStory && (
                    <div className="mt-4 space-y-4">
                      <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                        {message.sequence.map((scene, sceneIndex) => (
                          <div 
                            key={sceneIndex}
                            className="bg-white/90 rounded-lg p-3 shadow-sm"
                          >
                            <img 
                              src={`data:image/png;base64,${scene.image}`}
                              alt={scene.caption}
                              className="w-full h-48 object-cover rounded-lg mb-2"
                            />
                            <p className="text-sm font-medium text-gray-800">{scene.caption}</p>
                            <div className="flex items-center gap-2 mt-2">
                              <span className="text-xs px-2 py-1 bg-blue-50 rounded-full text-blue-600">
                                {scene.emotion}
                              </span>
                            </div>
                          </div>
                        ))}
                      </div>
                      <div className="flex justify-center">
                        <button
                          onClick={() => generateComicBookPDF(message.sequence)}
                          className="px-6 py-2 bg-purple-100 hover:bg-purple-200 text-purple-800 rounded-full text-sm transition-colors flex items-center gap-2"
                        >
                          <span>Download Story</span>
                          <span className="text-lg">📚</span>
                        </button>
                      </div>
                    </div>
                  )}

                  <div className="text-xs mt-1 opacity-70">
                    {message.timestamp}
                  </div>
                </div>
              </div>
            ))}
          </div>
        </div>

        <div className="border-t border-gray-200 bg-white/80 backdrop-blur-sm p-4">
          <div className="max-w-4xl mx-auto">
            <form onSubmit={handleSendMessage} className="flex gap-2">
              <input
                type="text"
                value={userInput}
                onChange={(e) => {
                  setUserInput(e.target.value);
                }}
                className="flex-1 p-3 border border-gray-300 rounded-lg focus:ring-2 focus:ring-blue-500 focus:border-transparent bg-white/90 text-sm"
                placeholder="Describe your scene..."
                disabled={isGenerating || inputDisabled}
              />
              <button
                type="submit"
                className={`px-6 py-2 rounded-lg transition-all transform hover:scale-105 text-sm font-medium ${
                  (isGenerating || inputDisabled)
                    ? 'bg-gray-400 cursor-not-allowed' 
                    : 'bg-gradient-to-r from-blue-500 to-blue-600 hover:from-blue-600 hover:to-blue-700 text-white'
                }`}
                disabled={isGenerating || inputDisabled}
              >
                {isGenerating ? 'Creating...' : '✨'}
              </button>
            </form>
          </div>
        </div>
      </div>
    </div>
  );
}

export default App;